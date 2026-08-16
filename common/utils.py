import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import numpy as np
import yaml


def get_user_item_interaction(user_item_matrix_df):
    """
        input: (item_id_1, item_id_2, ...)
        output: (user_id, item_id, ranking)
    """
    item_ids = user_item_matrix_df.columns
    user_item_matrix_df['user_id'] = user_item_matrix_df.index
    user_item_interaction_df =  pd.melt(user_item_matrix_df,
                                        id_vars=['user_id'],
                                        value_vars=item_ids,
                                        var_name='item_id',
                                        value_name='rating')
    
    mapping = {j:i for i,j in enumerate(user_item_interaction_df['item_id'].unique())}
    user_item_interaction_df['item_id'] = user_item_interaction_df['item_id'].map(mapping)
    user_item_interaction_df = user_item_interaction_df[user_item_interaction_df['rating']>0]
    return user_item_interaction_df

def scaling_numerical_columns(data):
    data = data.copy()

    numerical_columns = data.select_dtypes(include='number').columns
    scaler = MinMaxScaler()
    data.loc[:, numerical_columns] = scaler.fit_transform(
        data.loc[:, numerical_columns]
        )
    
    return data

def preprocess_metadata(data, type):
    """
        type: (user or item)
        data: dataframe
    """
    data = data.copy()

    if type == 'user':
        # scaling 
        data = scaling_numerical_columns(data)
        # dropping columns
        columns_to_be_dropped = ['first_name', 'last_name', 'email', 'ip_address']
        data = data.drop(columns_to_be_dropped, axis=1)
        # convert to dummy columns
        data = pd.get_dummies(data, columns=['gender'])
    else:
        data = scaling_numerical_columns(data)

    return data

def train_test_split_tensors():
    
    pass

def apply_random_dropout_batchwise(batch_input, p=0.15):
    
    user_ids_batch = batch_input[:,0].numpy()
    item_ids_batch = batch_input[:,1].numpy()

    # dim
    n_users = len(user_ids_batch)
    n_items = len(item_ids_batch)
    
    user_index_dropped = np.random.default_rng().choice(
        n_users, 
        size = int(n_users*p),
        replace=False
        )
    
    items_index_avilable_for_dropping = np.setdiff1d(
        np.arange(n_items),
        user_index_dropped
        )

    item_index_dropped = np.random.default_rng().choice(
        items_index_avilable_for_dropping,
        size = int(n_items*p),
        replace=False
        )
    
    user_ids_to_be_dropped, item_ids_to_be_dropped = user_index_dropped, item_index_dropped

    user_ids_to_be_dropped = user_ids_to_be_dropped.astype(np.int64)
    item_ids_to_be_dropped = item_ids_to_be_dropped.astype(np.int64)

    return user_ids_to_be_dropped, item_ids_to_be_dropped

def drop_values_before_batch_training(user_ids_to_be_dropped, item_ids_to_be_dropped, user_metadata, user_embedding, item_metadata, item_embedding):

    modified_user_embedding = user_embedding.clone()
    modified_user_metadata = user_metadata.clone()
    modified_item_embedding = item_embedding.clone()
    modified_item_metadata = item_metadata.clone()

    zeros_user = torch.zeros((len(user_ids_to_be_dropped),modified_user_embedding.shape[1]))
    zeros_item = torch.zeros((len(item_ids_to_be_dropped),modified_item_embedding.shape[1]))

    modified_user_embedding[user_ids_to_be_dropped, :] = zeros_user
    modified_item_embedding[item_ids_to_be_dropped, :] = zeros_item

    return modified_user_embedding, modified_user_metadata, modified_item_embedding, modified_item_metadata

def get_user_and_item_data(batch_input, dataset):
    user_ids, item_ids = batch_input[:,0].numpy().astype(np.int64), batch_input[:,1].numpy().astype(np.int64)
    item_metadata_ = dataset['item']['metadata'].drop('id', axis=1).copy()

    user_metadata = torch.tensor(dataset['user']['metadata'].iloc[user_ids,:].values, dtype=torch.float32)
    user_embedding = torch.tensor(dataset['user']['embedding'][user_ids,:], dtype=torch.float32)
    item_metadata = torch.tensor(item_metadata_.iloc[item_ids,:].values, dtype=torch.float32)
    item_embedding = torch.tensor(dataset['item']['embedding'][item_ids,:], dtype=torch.float32)

    return user_metadata, user_embedding, item_metadata, item_embedding

def get_model_config():
    with open('configs/config.yml', 'r') as file:
        config = yaml.safe_load(file)
    
    user_embedding_dim = config['model']['user_embedding_dim']
    item_metadata_dim = config['model']['item_metadata_dim']
    item_embedding_dim = config['model']['item_embedding_dim']
    user_metadata_dim = config['model']['user_metadata_dim']

    return user_embedding_dim, user_metadata_dim, item_embedding_dim, item_metadata_dim

def get_dimensions(*args):
    dimension = []
    for vec in args:
        dimension.append(vec.shape[1])
    return tuple(dimension)

def convert_list_to_tensor(*args):
    all_lists = []
    for lst in args:
        all_lists.append(torch.tensor(lst))
    return tuple(all_lists)