import torch
from models.DropOutNetModel import DropoutNetModel
from torch.optim import Adam
from torch.utils.data import TensorDataset
from torch import nn
import numpy as np

def apply_random_dropout_batchwise(user_ids_batch, item_ids_batch, p=0.15):
    # dim
    n_users = len(user_ids_batch)
    n_items = len(item_ids_batch)
    
    user_index_dropped = np.random.default_rng().choice(
        n_users, 
        size = int(n_users*p),
        repalce=False
        )
    
    items_index_avilable_for_dropping = np.setdiff1d(
        np.range(n_items),
        user_index_dropped
        )

    item_index_dropped = np.random.default_rng().choice(
        items_index_avilable_for_dropping,
        size = int(n_items*p),
        replace=False
        )
    
    user_ids_to_be_dropped, item_ids_to_be_dropped = user_ids_batch[user_index_dropped], item_ids_batch[item_index_dropped]
    return user_ids_to_be_dropped, item_ids_to_be_dropped

def drop_values_before_batch_training(ids_to_be_dropped, user_embedding, user_metadata, item_embedding, item_metadata):
    modified_user_embedding = user_embedding.copy()
    modified_user_metadata = user_metadata.copy()
    modified_item_embedding = item_embedding.copy()
    modified_item_metadata = item_metadata.copy()

    zeros = torch.zeros((64,len(ids_to_be_dropped)))
    modified_user_embedding[ids_to_be_dropped, :] = zeros
    modified_user_metadata[ids_to_be_dropped, :] = zeros
    modified_item_embedding[ids_to_be_dropped, :] = zeros
    modified_item_metadata[ids_to_be_dropped, :] = zeros
    return modified_user_embedding, modified_user_metadata, modified_item_embedding, modified_item_metadata

def get_user_and_item_data(batch_input, dataset):
    user_ids, item_ids = batch_input
    user_data = dataset['user'][user_ids,:]
    item_data = dataset['item'][item_ids,:]
    return user_data, item_data

def train(model, lr, epochs, dataloader, dataset):
    model.train()
    optimizer = Adam(lr=lr, params=model.parameters())
    loss = nn.MSELoss()

    for epoch in epochs:
        for batch_input, batch_output in dataloader:
            optimizer.zero_grad()
            # get the user and item data
            user_data, item_data = get_user_and_item_data(batch_input, dataset)
            user_embedding, user_metadata = user_data
            item_embedding, item_metadata = item_data
            # random dropout of user and item embedding
            ids_to_be_dropped, = apply_random_dropout_batchwise(batch_input)
            user_embedding, user_metadata, item_embedding, item_metadata = drop_values_before_batch_training(ids_to_be_dropped,
                                                                                                             user_embedding=user_embedding,
                                                                                                             user_metadata=user_metadata,
                                                                                                             item_embedding=item_embedding,
                                                                                                             item_metadata=item_metadata)
            # model prediction
            relevance_score_predicted = model(item_embedding=item_embedding,
                                              item_metadata=item_metadata,
                                              user_embedding=user_embedding,
                                              user_metadata=user_metadata)
            
            Loss = loss(relevance_score_predicted, batch_output)
            Loss.backwards()
            optimizer.step()
        print(f'Epoch: {epoch} | Loss: {loss}')

    


    