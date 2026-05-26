import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import time
from dataset import CloudDataset
from model import MultispectralResNetUNet
from utils import iou_metric, acc_metric

def train_model(model, train_dl, valid_dl, loss_fn, optimizer, epochs=10):
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loss, valid_loss = [], []
    valid_iou, valid_acc = [], []

    for epoch in range(epochs):
        print(f'Epoch {epoch}/{epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
                dataloader = train_dl
            else:
                model.eval()
                dataloader = valid_dl

            running_loss = 0.0
            running_iou = 0.0
            running_acc = 0.0

            for x, y in dataloader:
                x = x.to(device)
                y = y.to(device)

                if phase == 'train':
                    optimizer.zero_grad()
                    outputs = model(x)
                    loss = loss_fn(outputs, y)
                    loss.backward()
                    optimizer.step()
                else:
                    with torch.no_grad():
                        outputs = model(x)
                        loss = loss_fn(outputs, y.long())

                # Calculamos métricas
                from utils import iou_metric, acc_metric
                iou = iou_metric(outputs, y)
                acc = acc_metric(outputs, y)

                running_loss += loss.item() * dataloader.batch_size
                running_iou += iou.item() * dataloader.batch_size
                running_acc += acc.item() * dataloader.batch_size

            # Promedios de la época
            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_iou = running_iou / len(dataloader.dataset)
            epoch_acc = running_acc / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | IoU: {epoch_iou:.4f}')

            if phase == 'train':
                train_loss.append(epoch_loss)
            else:
                valid_loss.append(epoch_loss)
                valid_iou.append(epoch_iou)
                valid_acc.append(epoch_acc)

    time_elapsed = time.time() - start
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')    
    return train_loss, valid_loss, valid_iou, valid_acc

if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    from dataset import CloudDataset
    from model import MultispectralResNetUNet
    from torch.utils.data import DataLoader
    
    base_path = Path('./data/raw')
    
    if not base_path.exists():
        print("Advertencia: Asegúrate de descargar los datos en ./data/raw/")
    else:
        # Carga de datos
        data = CloudDataset(
            base_path/'train_red', base_path/'train_green', base_path/'train_blue', 
            base_path/'train_nir', base_path/'train_gt'
        )
        train_ds, valid_ds = torch.utils.data.random_split(data, (5800, len(data) - 5800))
        train_dl = DataLoader(train_ds, batch_size=10, shuffle=True)
        valid_dl = DataLoader(valid_ds, batch_size=10, shuffle=False)
        
        # Inicialización
        model = MultispectralResNetUNet(in_channels=4, out_channels=2)
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        # Entrenamiento
        train_loss, valid_loss, val_iou, val_acc = train_model(
            model, train_dl, valid_dl, loss_fn, optimizer, epochs=10
        )
        
        # Generar Reporte Automático CSV
        reports_dir = Path('./reports')
        
        df_metrics = pd.DataFrame({
            'epoch': range(len(train_loss)),
            'train_loss': [round(l, 4) for l in train_loss],
            'valid_loss': [round(l, 4) for l in valid_loss],
            'val_accuracy': [round(m, 4) for m in val_acc],
            'val_iou': [round(m, 4) for m in val_iou]
        })
        
        csv_path = reports_dir / 'training_metrics.csv'
        df_metrics.to_csv(csv_path, index=False)
        print(f"Reporte exportado exitosamente en: {csv_path}")
        