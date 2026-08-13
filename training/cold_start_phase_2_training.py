from models.DropOutNetModel import DropoutNetModel
from torch.optim import Adam
from torch.utils.data import TensorDataset
from torch import nn

def apply_dropout_batchwise():
    pass

def train(model, lr, epochs, dataloader):
    model.train()
    optimizer = Adam(lr=lr, params=model.parameters())
    loss = nn.MSELoss()

    for epoch in epochs:
        for batch_input, batch_output in dataloader:
            optimizer.zero_grad()
            batch_pred = model(batch_input)
            Loss = loss(batch_pred, batch_output)
            Loss.backwards()
            optimizer.step()
        print(f'Epoch: {epoch} | Loss: {loss}')

    


    