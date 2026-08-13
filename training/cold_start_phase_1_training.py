import implicit
from common.logger import get_logger
import numpy as np
from scipy.sparse import csr_matrix

logger = get_logger('ml_service')

def get_user_and_item_embeddings(user_item_matrix: np.ndarray):
    user_item_matrix = csr_matrix(user_item_matrix)

    model = implicit.als.AlternatingLeastSquares(
        factors=64,
        iterations=15,
        regularization=0.05,
        random_state=42
    )

    logger.info('Started Training ALS Model...')
    model.fit(user_item_matrix)
    logger.info('Completed Training ALS Model...')
    user_embedding, item_embedding = model.user_factors, model.item_factors

    return user_embedding, item_embedding

if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv('data/user_rating_matrix_df.csv')
    user_item_matrix = df.values
    user_embedding, item_embedding = get_user_and_item_embeddings(user_item_matrix)
    print(user_embedding.shape)
    # print(user_embedding[0].shape)
    print(item_embedding.shape)
