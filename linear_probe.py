import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import copy
import time
from torch.utils.tensorboard import SummaryWriter


from models.resnet_simclr import ResNetSimCLR


def get_encoder(model: nn.Module) -> nn.Module:
    return model.backbone


def evaluate(encoder, clf, loader, device):
    encoder.eval()
    clf.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        h = encoder(x)
        logits = clf(h)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./datasets", type=str)
    parser.add_argument("--dataset-name", default="cifar10", choices=["stl10", "cifar10"], help="dataset name")
    parser.add_argument("--arch", default="resnet50", type=str)
    parser.add_argument("--out-dim", default=128, type=int)  # only used to instantiate same SimCLR wrapper
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--epochs", default=30, type=int)     # linear probing suele converger rápido
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--disable-cuda", action="store_true")
    args = parser.parse_args()

    run_dir = os.path.join("runs_linear_probe", os.path.basename(os.path.dirname(args.checkpoint)))
    writer = SummaryWriter(log_dir=run_dir)

    # guardar config para el informe (opcional pero útil)
    with open(os.path.join(run_dir, "config.txt"), "w") as f:
        for k, v in vars(args).items():
            f.write(f"{k}: {v}\n")
        f.write(f"checkpoint: {args.checkpoint}\n")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.disable_cuda) else "cpu")

    # --- Data (standard CIFAR-10 supervised transforms) ---
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
       # transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        #transforms.Normalize(mean, std),
    ])

    if args.dataset_name == "cifar10":
        train_ds = datasets.CIFAR10(
            root=args.data,
            train=True,
            download=False,
            transform=train_tf
        )
        test_ds = datasets.CIFAR10(
            root=args.data,
            train=False,
            download=False,
            transform=test_tf
        )

    elif args.dataset_name == "stl10":
        train_ds = datasets.STL10(
            root=args.data,
            split="train",
            download=False,
            transform=train_tf
        )
        test_ds = datasets.STL10(
            root=args.data,
            split="test",
            download=False,
            transform=test_tf
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True)

    # --- Load SimCLR model weights ---
    ckpt = torch.load(args.checkpoint, map_location=device)
    simclr_model = ResNetSimCLR(base_model=args.arch, out_dim=args.out_dim).to(device)
    simclr_model.load_state_dict(ckpt["state_dict"], strict=True)

    D = simclr_model.backbone.fc[0].in_features

    # Build clean encoder (same weights, no projection head)
    encoder = copy.deepcopy(simclr_model.backbone).to(device)
    encoder.fc = nn.Identity()

    encoder.eval()
    print("h dim:", encoder(torch.randn(1,3,32,32).to(device)).shape)
    for p in encoder.parameters():
        p.requires_grad = False

    # Representation dim
    clf = nn.Linear(D, 10).to(device)
    opt = torch.optim.SGD(clf.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    crit = nn.CrossEntropyLoss()


    # --- Train linear classifier ---
    for epoch in tqdm(range(1, args.epochs + 1)):
        clf.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            x, y = x.to(device), y.to(device)

            with torch.no_grad():
                h = encoder(x)

            logits = clf(h)
            
            loss = crit(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += loss.item() * y.size(0)

            pred = logits.argmax(dim=1)
            correct_train += (pred == y).sum().item()
            total_train += y.size(0)

        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100.0 * correct_train / total_train
        acc = evaluate(encoder, clf, test_loader, device)

        print(f"[epoch {epoch}] train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  test_acc={acc:.2f}%")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)
        writer.add_scalar("acc/test", acc, epoch)
        writer.add_scalar("lr", opt.param_groups[0]["lr"], epoch)
        writer.flush()




if __name__ == "__main__":
    main()
