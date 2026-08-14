from .cold_start_phase_1_training import get_user_and_item_embeddings
from common.utils import preprocess_metadata, get_user_item_interaction
from common.s3_utils import load_data_from_s3, save_model_to_s3_bucket
from torch.utils.data import TensorDataset, DataLoader
import torch
from models.DropOutNetModel import DropoutNetModel
from .cold_start_phase_2_training import train
from common.logger import get_logger
import onnx

logger = get_logger('ml_service')

def run():
    user_item_matrix_df, user_metadata, item_metadata = load_data_from_s3()
    logger.info('User and Item data successfully loaded from S3')

    user_item_matrix = user_item_matrix_df.values
    logger.info('Started First-Phase Cold-Start Training...')
    user_embedding, item_embedding = get_user_and_item_embeddings(user_item_matrix)
    logger.info('Successfully completed First Coldd-Start Training...')

    user_item_interation_df = get_user_item_interaction(user_item_matrix_df)

    user_metadata = preprocess_metadata(user_metadata, type='user')
    item_metadata = preprocess_metadata(item_metadata, type='item')

    X, y = user_item_interation_df.iloc[:,:-1], user_item_interation_df.iloc[:,-1]

    dataset = TensorDataset(torch.tensor(X.values, dtype=torch.float32),
                            torch.tensor(y.values, dtype=torch.float32)
                        )
    dataloader = DataLoader(dataset, batch_size=32)
    metadata = {
        'user': {'metadata': user_metadata, 'embedding': user_embedding},
        'item': {'metadata': item_metadata, 'embedding': item_embedding}
        }

    user_embedding_dim = user_embedding.shape[1]
    item_embedding_dim = item_embedding.shape[1]
    user_metadata_dim = user_metadata.shape[1]
    item_metadata_dim = item_metadata.shape[1]-1

    model = DropoutNetModel(user_embedding_dim=user_embedding_dim,
                            item_embedding_dim=item_embedding_dim,
                            user_metadata_dim=user_metadata_dim,
                            item_metadata_dim=item_metadata_dim)
    logger.info('DropoutNet Model loaded successfully')
    logger.info('Started Second-Phase Cold-Start Training...')
    train(model, lr=3e-4, epochs=10, dataloader=dataloader, metadata=metadata)
    logger.info('Successfully completed Second Cold-Start Training...')

    save_model_to_s3_bucket(model)
    logger.info('successfully saved the Cold-Start Model to s3')

if __name__ == '__main__':
    run()
