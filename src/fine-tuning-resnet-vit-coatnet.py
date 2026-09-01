#!/usr/bin/env python
# coding: utf-8

# # 1 - imports
# 
# key libraries:
# - torch
# - timm
# - medmenist
# - sklearn
# - matplotlib

# In[1]:


# get_ipython().system('pip install timm')
# get_ipython().system('pip install medmnist')


# In[2]:


import os
import time
import json
import math
import warnings
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
import timm
import medmnist
from medmnist import PathMNIST, BloodMNIST, DermaMNIST
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    recall_score, classification_report, confusion_matrix
)
from sklearn.utils.multiclass import unique_labels
from sklearn.preprocessing import label_binarize

from scipy.stats import f_oneway, ttest_ind
from itertools import combinations

warnings.filterwarnings("ignore")


# # 2 - settings
# 
# define the config of hyperparameters, image size, dataset infos and auxiliary functions to seed definition and torch device control

# In[3]:


CONFIG = {
    # Datasets a rodar: "pathmnist", "bloodmnist", "dermamnist"
    "datasets": ["pathmnist", "bloodmnist", "dermamnist"],

    # Modelos a rodar: "resnet18", "vit", "coatnet"
    "models": ["resnet18", "vit", "coatnet"],

    # Seeds para rodadas múltiplas
    "seeds": [42, 123, 2024],

    # Treinamento
    "epochs": 50,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 5,
    "train_ratio": 0.70,

    "output_dir": "./outputs_finetuning",
}

IMG_SIZE = 224
DATASETS_INFO = {
    "pathmnist":  {"class": PathMNIST,  "num_classes": 9},
    "bloodmnist": {"class": BloodMNIST, "num_classes": 8},
    "dermamnist": {"class": DermaMNIST, "num_classes": 7}
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)

def definir_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def obter_dispositivo() -> torch.device:
    if not torch.cuda.is_available():
        print("⚠️ Nenhuma GPU disponível. Usando CPU.")
        return torch.device("cpu")

    num_gpus = torch.cuda.device_count()
    melhor_gpu = 0
    maior_memoria_livre = 0

    print(f"🔍 Encontradas {num_gpus} GPUs. Verificando memória VRAM...")

    for i in range(num_gpus):
        livre, total = torch.cuda.mem_get_info(i)
        livre_gb = livre / (1024 ** 3)
        total_gb = total / (1024 ** 3)
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} | Livre: {livre_gb:.2f} GB / {total_gb:.2f} GB")

        if livre > maior_memoria_livre:
            maior_memoria_livre = livre
            melhor_gpu = i

    print(f"\n✅ Selecionando GPU {melhor_gpu} para o treinamento.")

    # Força o PyTorch a usar a GPU selecionada como padrão nesta sessão
    torch.cuda.set_device(melhor_gpu)
    return torch.device(f"cuda:{melhor_gpu}")

# Testando a função
dispositivo = obter_dispositivo()


# # 3 - data prep
# 
# defs
# - `obter_transformacoes`: transform in tensores normalizeds, with data aug by flips and color jitter
# - `carregar_datasets`: load train and evaluation tensors and return it divided into train, val and test

# In[4]:


def obter_transformacoes(treino: bool = True) -> transforms.Compose:
    media_imagenet = [0.485, 0.456, 0.406]
    std_imagenet   = [0.229, 0.224, 0.225]
    if treino:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=media_imagenet, std=std_imagenet),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=media_imagenet, std=std_imagenet),
    ])


def carregar_datasets(nome_dataset: str, config: dict):
    DatasetClass = DATASETS_INFO[nome_dataset]["class"]
    tf_tr = obter_transformacoes(treino=True)
    tf_ev = obter_transformacoes(treino=False)

    ds_base = DatasetClass(split="train", transform=tf_tr, download=True, size=28)
    ds_eval = DatasetClass(split="train", transform=tf_ev, download=True, size=28)
    ds_test = DatasetClass(split="test",  transform=tf_ev, download=True, size=28)

    n_total = len(ds_base)
    indices = np.random.permutation(n_total)

    n_tr  = int(config["train_ratio"] * n_total)
    # val pega o restante após treino — ignora val_ratio para não desperdiçar dados
    idx_tr  = indices[:n_tr]
    idx_val = indices[n_tr:]  # tudo que não é treino vira val

    def make_loader(ds, idx, shuffle):
        return DataLoader(
            Subset(ds, idx),
            batch_size=config["batch_size"],
            shuffle=shuffle,
            num_workers=8,
            pin_memory=True,
            drop_last=shuffle,  # evita batch de size=1 que quebra o squeeze
        )

    test_loader = DataLoader(
        ds_test,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )

    return (
        make_loader(ds_base, idx_tr,  True),
        make_loader(ds_eval, idx_val, False),
        test_loader,
        DATASETS_INFO[nome_dataset]["num_classes"]
    )


# # 4 - models
# 
# implements lora tuning and creation of all models

# In[5]:


def construir_modelo(model_name: str, estrategia: str, num_classes: int) -> nn.Module:
    estrategia = estrategia.upper()

    if model_name == "resnet18":
        modelo = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        modelo.fc = nn.Linear(modelo.fc.in_features, num_classes)

        if estrategia == "LP":
            for p in modelo.parameters(): p.requires_grad = False
            for p in modelo.fc.parameters(): p.requires_grad = True
        elif estrategia == "PFT":
            for p in modelo.parameters(): p.requires_grad = False
            for p in modelo.layer4.parameters(): p.requires_grad = True
            for p in modelo.fc.parameters(): p.requires_grad = True
        elif estrategia == "FFT":
            for p in modelo.parameters(): p.requires_grad = True

    elif model_name == "vit":
        modelo = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=num_classes)
        if estrategia == "LP":
            for p in modelo.parameters(): p.requires_grad = False
            for p in modelo.head.parameters(): p.requires_grad = True
        elif estrategia == "PFT":
            for p in modelo.parameters(): p.requires_grad = False
            for bloco in modelo.blocks[-2:]:
                for p in bloco.parameters(): p.requires_grad = True
            for p in modelo.norm.parameters(): p.requires_grad = True
            for p in modelo.head.parameters(): p.requires_grad = True
        elif estrategia == "FFT":
            for p in modelo.parameters(): p.requires_grad = True

    elif model_name == "coatnet":
        modelo = timm.create_model("coatnet_nano_rw_224.sw_in1k", pretrained=True, num_classes=num_classes)
        if estrategia == "LP":
            for p in modelo.parameters(): p.requires_grad = False
            for p in modelo.head.parameters(): p.requires_grad = True
        elif estrategia == "PFT":
            for p in modelo.parameters(): p.requires_grad = False
            if hasattr(modelo, 'stages'):
                for p in modelo.stages[-1].parameters(): p.requires_grad = True
            for p in modelo.head.parameters(): p.requires_grad = True
        elif estrategia == "FFT":
            for p in modelo.parameters(): p.requires_grad = True

    return modelo


# # 5 - train cell
# 
# here the train is done and the plots are done too

# In[6]:


class EarlyStopping:
    def __init__(self, paciencia=7):
        self.paciencia = paciencia
        self.melhor_perda = np.inf
        self.contador = 0

    def passo(self, val_loss):
        if val_loss < self.melhor_perda:
            self.melhor_perda = val_loss
            self.contador = 0
            return False
        self.contador += 1
        return self.contador >= self.paciencia

def treinar_avaliar_epoca(modelo, loader, criterio, otimizador, scaler, dispositivo, treino=True):
    if treino: modelo.train()
    else: modelo.eval()

    perda_total, corretos, total = 0.0, 0, 0
    lista_y, lista_prob = [], []

    for imagens, rotulos in loader:
        imagens, rotulos = imagens.to(dispositivo), rotulos.squeeze(1).long().to(dispositivo)
        if treino: otimizador.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(treino):
            with torch.cuda.amp.autocast():
                saidas = modelo(imagens)
                perda = criterio(saidas, rotulos)

            if treino:
                scaler.scale(perda).backward()
                scaler.step(otimizador)
                scaler.update()
            else:
                probs = torch.softmax(saidas.float(), dim=1)
                lista_y.append(rotulos.cpu().numpy())
                lista_prob.append(probs.cpu().numpy())

        perda_total += perda.item() * imagens.size(0)
        corretos += saidas.argmax(1).eq(rotulos).sum().item()
        total += imagens.size(0)

    if treino:
        return perda_total / total, corretos / total
    return perda_total / total, corretos / total, np.concatenate(lista_y), np.concatenate(lista_prob)

def salvar_relatorios_e_plots(nome_dataset, model_name, estrategia, y_true, y_pred, y_prob, historico, config, seed, num_classes):
    prefix = f"{model_name}_{nome_dataset}_{estrategia}_seed{seed}"
    pasta_destino = os.path.join(config['output_dir'], nome_dataset, model_name, estrategia)
    os.makedirs(pasta_destino, exist_ok=True)

    # Matriz de confusão — CSV com índices explícitos de classe
    cm = confusion_matrix(y_true, y_pred)
    classes = [str(i) for i in range(num_classes)]
    pd.DataFrame(cm, index=[f"real_{c}" for c in classes],
                     columns=[f"pred_{c}" for c in classes]) \
      .to_csv(os.path.join(pasta_destino, f"{prefix}_cm.csv"))

    # Learning curves — uma linha por época
    pd.DataFrame({
        "epoca":     range(1, len(historico["perda_tr"]) + 1),
        "perda_tr":  historico["perda_tr"],
        "perda_val": historico["perda_val"],
        "acc_tr":    historico["acc_tr"],
        "acc_val":   historico["acc_val"],
    }).to_csv(os.path.join(pasta_destino, f"{prefix}_learning_curves.csv"), index=False)

    # Classification report por classe
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose() \
      .to_csv(os.path.join(pasta_destino, f"{prefix}_class_report.csv"))

# ==============================================================================
# BLOCO DE AVALIAÇÃO ESTATÍSTICA (NOVO)
# ==============================================================================
def realizar_testes_estatisticos(config):
    arquivo_detalhado = f"{config['output_dir']}/resultado_detalhado.csv"
    if not os.path.exists(arquivo_detalhado):
        print("\n⚠️ Arquivo de resultados detalhados não encontrado. Impossível rodar testes.")
        return

    df = pd.read_csv(arquivo_detalhado)
    print("\n" + "="*60)
    print("📊 AVALIAÇÃO ESTATÍSTICA (P-Valor) - Baseada no F1-Score")
    print("="*60)

    # Compara os modelos dentro do mesmo dataset e mesma estratégia
    for dataset in df['dataset'].unique():
        for est in df['estrategia'].unique():
            df_filtro = df[(df['dataset'] == dataset) & (df['estrategia'] == est)]
            modelos = df_filtro['modelo'].unique()

            if len(modelos) > 1:
                print(f"\n🔹 [Dataset: {dataset} | Estratégia: {est}]")

                # 1. ANOVA (Análise de Variância)
                grupos = [df_filtro[df_filtro['modelo'] == m]['f1'].values for m in modelos]

                # Previne erro se alguma seed falhou e os grupos têm tamanhos diferentes
                try:
                    stat, p_anova = f_oneway(*grupos)
                    print(f"  > ANOVA Geral (Todos os modelos): p-valor = {p_anova:.4f}")

                    if p_anova < 0.05:
                        print("    * Conclusão: Há diferença estatisticamente significativa entre os modelos!")
                        print("    * Teste-T Pareado (Welch):")

                        # 2. Teste-T Pareado dois a dois
                        for m1, m2 in combinations(modelos, 2):
                            g1 = df_filtro[df_filtro['modelo'] == m1]['f1'].values
                            g2 = df_filtro[df_filtro['modelo'] == m2]['f1'].values

                            # equal_var=False aplica o Teste-T de Welch (melhor quando as variâncias / CV divergem)
                            _, p_t = ttest_ind(g1, g2, equal_var=False) 
                            marca = "🌟 SIGNIFICATIVO" if p_t < 0.05 else "❌ EMPATE TÉCNICO"

                            print(f"      - {m1} vs {m2} -> p: {p_t:.4f} [{marca}]")
                    else:
                        print("    * Conclusão: Estatisticamente, os modelos performaram da mesma forma (Empate Técnico).")
                except Exception as e:
                    print(f"    * Erro ao calcular estatística para {dataset}/{est}: {e}")

# ==============================================================================
# PIPELINE PRINCIPAL ATUALIZADO
# ==============================================================================
def executar_pipeline(config):
    dispositivo = obter_dispositivo()
    resultados_agregados = []
    resultados_detalhados = []  # Armazena cada seed individualmente para o P-valor
    estrategias = ["LP", "PFT", "FFT"]

    for nome_dataset in config["datasets"]:
        for model_name in config["models"]:
            for estrategia in estrategias:

                metricas_seeds = []
                print(f"\n{'='*50}\nDataset: {nome_dataset} | Modelo: {model_name} | Estratégia: {estrategia}\n{'='*50}")

                for seed in config["seeds"]:
                    print(f"--- Seed: {seed} ---")
                    definir_seed(seed)

                    train_loader, val_loader, test_loader, num_classes = carregar_datasets(nome_dataset, config)

                    modelo = construir_modelo(model_name, estrategia, num_classes).to(dispositivo)
                    otimizador = AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=config["learning_rate"], weight_decay=config["weight_decay"])
                    scheduler = CosineAnnealingLR(otimizador, T_max=config["epochs"], eta_min=1e-6)
                    criterio = nn.CrossEntropyLoss()
                    scaler = torch.cuda.amp.GradScaler()
                    early_stopping = EarlyStopping(paciencia=config["early_stopping_patience"])

                    historico = {"perda_tr": [], "perda_val": [], "acc_tr": [], "acc_val": []}
                    best_val_loss = np.inf
                    best_weights = None

                    for epoca in range(1, config["epochs"] + 1):
                        inicio_epoca = time.time()
                        loss_tr, acc_tr = treinar_avaliar_epoca(modelo, train_loader, criterio, otimizador, scaler, dispositivo, treino=True)
                        loss_val, acc_val, _, _ = treinar_avaliar_epoca(modelo, val_loader, criterio, None, scaler, dispositivo, treino=False)
                        scheduler.step()

                        historico["perda_tr"].append(loss_tr); historico["acc_tr"].append(acc_tr)
                        historico["perda_val"].append(loss_val); historico["acc_val"].append(acc_val)

                        tempo_epoca = time.time() - inicio_epoca
                        print(f"    Época {epoca:02d}/{config['epochs']} [{tempo_epoca:.1f}s] - Loss TR: {loss_tr:.4f} | Acc TR: {acc_tr:.4f} || Loss VAL: {loss_val:.4f} | Acc VAL: {acc_val:.4f}")

                        if loss_val < best_val_loss:
                            best_val_loss = loss_val
                            best_weights = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}

                        if early_stopping.passo(loss_val):
                            print(f"  Early stopping na época {epoca}")
                            break

                    modelo.load_state_dict(best_weights)
                    _, _, y_true, y_prob = treinar_avaliar_epoca(modelo, test_loader, criterio, None, scaler, dispositivo, treino=False)
                    y_pred = np.argmax(y_prob, axis=1)

                    acc    = accuracy_score(y_true, y_pred)
                    f1     = f1_score(y_true, y_pred, average="macro", zero_division=0)
                    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

                    classes_presentes = np.unique(y_true)
                    if len(classes_presentes) == num_classes:
                        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
                        auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
                    else:
                        auc = float("nan")
                        print(f"  ⚠️ AUC ignorado: {len(classes_presentes)}/{num_classes} classes no teste")

                    print(f"  Acc: {acc:.4f} | F1: {f1:.4f} | Recall: {recall:.4f} | AUC: {auc:.4f}")

                    # Salva métricas para o cálculo atual
                    metricas_seeds.append({"acc": acc, "f1": f1, "recall": recall, "auc": auc})

                    # Salva métricas brutas no registro detalhado (necessário para estatística)
                    resultados_detalhados.append({
                        "dataset": nome_dataset, "modelo": model_name, "estrategia": estrategia, "seed": seed,
                        "acc": acc, "f1": f1, "recall": recall, "auc": auc
                    })

                    salvar_relatorios_e_plots(nome_dataset, model_name, estrategia, y_true, y_pred, y_prob, historico, config, seed, num_classes)

                    del modelo, otimizador, scheduler, scaler, best_weights
                    torch.cuda.empty_cache()

                # Agregação das 3 Seeds e Cálculo do CV
                cols = ["acc", "f1", "recall", "auc"]
                df_metrics = pd.DataFrame(metricas_seeds)

                media = df_metrics[cols].mean().to_dict()
                std   = df_metrics[cols].std(ddof=1).to_dict()

                # Evita divisão por zero se a média for 0
                cv = {k: ((std[k] / media[k]) * 100) if media[k] > 0 else 0 for k in cols}

                print(f"\n[{estrategia}] Acc: {media['acc']:.4f}±{std['acc']:.4f} (CV: {cv['acc']:.2f}%) | "
                      f"F1: {media['f1']:.4f}±{std['f1']:.4f} (CV: {cv['f1']:.2f}%)")

                resultados_agregados.append({
                    "dataset": nome_dataset,
                    "modelo": model_name,
                    "estrategia": estrategia,
                    "media_acc": media["acc"], "std_acc": std["acc"], "cv_acc_perc": cv["acc"],
                    "media_f1": media["f1"],  "std_f1": std["f1"], "cv_f1_perc": cv["f1"],
                    "media_recall": media["recall"], "std_recall": std["recall"], "cv_recall_perc": cv["recall"],
                    "media_auc": media["auc"], "std_auc": std["auc"], "cv_auc_perc": cv["auc"],
                })

    # Salva o arquivo Agregado (com Médias e CV)
    pd.DataFrame(resultados_agregados).to_csv(
        f"{config['output_dir']}/resultado_geral_summary.csv", index=False
    )

    # Salva o arquivo Detalhado (Todas as Seeds)
    pd.DataFrame(resultados_detalhados).to_csv(
        f"{config['output_dir']}/resultado_detalhado.csv", index=False
    )

    print("\n✅ Treinamento Finalizado. Iniciando Testes Estatísticos...")

    # Engatilha os testes estatísticos baseados no CSV detalhado recém-gerado
    realizar_testes_estatisticos(config)


# Chama o pipeline
if __name__ == "__main__":
    executar_pipeline(CONFIG)


# # extra
# 
# teste de out-features do qkv