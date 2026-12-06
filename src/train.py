"""Train and evaluate PlantVillage leaf classification."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
from model import build_model, save_checkpoint

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/plantvillage")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--output_dir", default="results")
    args = p.parse_args()
    seed_everything(args.seed)
    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}. See data/README.md.")
    classes = sorted([x.name for x in data_dir.iterdir() if x.is_dir()])
    if len(classes) < 2: raise ValueError("Expected at least two class folders.")
    # ImageFolder index mapping is sorted class-folder order.
    eval_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.75,1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    base = datasets.ImageFolder(str(data_dir), transform=eval_tf)
    targets = np.array(base.targets); indices = np.arange(len(targets))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=args.seed, stratify=targets)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=args.seed, stratify=targets[temp_idx])
    train_ds = Subset(datasets.ImageFolder(str(data_dir), transform=train_tf), train_idx)
    val_ds, test_ds = Subset(base, val_idx), Subset(base, test_idx)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders = {k: DataLoader(ds, batch_size=args.batch_size, shuffle=(k=="train"),
        num_workers=2, pin_memory=(device=="cuda")) for k,ds in
        [("train",train_ds),("val",val_ds),("test",test_ds)]}
    model = build_model(len(classes), pretrained=True).to(device)
    # Freeze feature extractor for a stable, quick transfer-learning MVP.
    for param in model.features.parameters(): param.requires_grad = False
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
    history = {"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[]}
    best_val = float("inf")
    for epoch in range(args.epochs):
        row = {}
        for phase in ("train","val"):
            model.train(phase=="train"); total_loss=0; correct=0; count=0
            for x,y in loaders[phase]:
                x,y=x.to(device),y.to(device)
                if phase=="train": optimizer.zero_grad()
                with torch.set_grad_enabled(phase=="train"):
                    logits=model(x); loss=criterion(logits,y)
                    if phase=="train": loss.backward(); optimizer.step()
                total_loss += loss.item()*len(y)
                correct += (logits.argmax(1)==y).sum().item(); count += len(y)
            row[phase+"_loss"]=total_loss/count
            row[phase+"_acc"]=correct/count
            history[phase+"_loss"].append(row[phase+"_loss"])
            history[phase+"_acc"].append(row[phase+"_acc"])
        print(f"Epoch {epoch+1}/{args.epochs}: train loss={row['train_loss']:.4f}, "
              f"val loss={row['val_loss']:.4f}, train acc={row['train_acc']:.4f}, val acc={row['val_acc']:.4f}")
        if row["val_loss"] < best_val:
            best_val=row["val_loss"]
            save_checkpoint(out/"best_model.pt", model, classes)
    # Load best validation checkpoint before one final test evaluation.
    ckpt=torch.load(out/"best_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    ys,ps=[],[]
    with torch.no_grad():
        for x,y in loaders["test"]:
            pred=model(x.to(device)).argmax(1).cpu().numpy()
            ys.extend(y.numpy()); ps.extend(pred)
    report=classification_report(ys,ps,target_names=classes,output_dict=True,zero_division=0)
    metrics={"test_accuracy":float(accuracy_score(ys,ps)),
             "macro_f1":float(f1_score(ys,ps,average="macro")),
             "classification_report":report,"class_names":classes,
             "split_sizes":{"train":len(train_idx),"validation":len(val_idx),"test":len(test_idx)},
             "seed":args.seed,"epochs":args.epochs,"device":device}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    cm=confusion_matrix(ys,ps)
    fig,ax=plt.subplots(figsize=(max(8,len(classes)*0.35),max(6,len(classes)*0.30)))
    im=ax.imshow(cm,interpolation="nearest"); fig.colorbar(im,ax=ax)
    ax.set(title="PlantVillage test confusion matrix",xlabel="Predicted label",ylabel="True label")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes,rotation=90,fontsize=6); ax.set_yticklabels(classes,fontsize=6)
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(history["train_loss"],label="train"); axes[0].plot(history["val_loss"],label="validation")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(history["train_acc"],label="train"); axes[1].plot(history["val_acc"],label="validation")
    axes[1].set_title("Accuracy"); axes[1].legend()
    for ax in axes: ax.set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(out/"learning_curves.png",dpi=180); plt.close(fig)
    (out/"history.json").write_text(json.dumps(history,indent=2))
    print(json.dumps({"test_accuracy":metrics["test_accuracy"],"macro_f1":metrics["macro_f1"]},indent=2))
if __name__=="__main__": main()
