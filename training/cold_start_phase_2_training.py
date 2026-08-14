import torch
from models.DropOutNetModel import DropoutNetModel
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader
from torch import nn
from common.utils import get_user_and_item_data, apply_random_dropout_batchwise, drop_values_before_batch_training


def train(model, lr, epochs, dataloader, metadata):
    model.train()
    optimizer = Adam(lr=lr, params=model.parameters())
    loss = nn.MSELoss()

    for epoch in range(epochs):
        for batch_input, batch_output in dataloader:
            optimizer.zero_grad()
            # get the user and item data
            user_metadata, user_embedding, item_metadata, item_embedding = get_user_and_item_data(batch_input, metadata)
            # random dropout of user and item embedding
            user_ids_to_be_dropped, item_ids_to_be_dropped = apply_random_dropout_batchwise(batch_input)
            user_embedding, user_metadata, item_embedding, item_metadata = drop_values_before_batch_training(user_ids_to_be_dropped,
                                                                                                             item_ids_to_be_dropped, 
                                                                                                             user_metadata,
                                                                                                             user_embedding,
                                                                                                             item_metadata,
                                                                                                             item_embedding
                                                                                                            )
            # model prediction
            relevance_score_predicted = model(item_embedding=item_embedding,
                                              item_metadata=item_metadata,
                                              user_embedding=user_embedding,
                                              user_metadata=user_metadata)
            
            Loss = loss(relevance_score_predicted, batch_output)
            Loss.backward()
            optimizer.step()
        print(f'Epoch: {epoch+1} | Loss: {Loss}')



    


    