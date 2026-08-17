from common.s3_utils import load_pytorch_model_from_s3
from common.utils import get_dimensions, convert_list_to_tensor
from models.DropOutNetModel import DropoutNetModel

def get_rank_of_all_plots__for_user(user_embedding, user_metadata, item_embedding, item_metadata):
    user_embedding, user_metadata, item_embedding, item_metadata = convert_list_to_tensor(user_embedding,user_metadata,item_embedding,item_metadata)
    user_embedding_dim, user_metadata_dim, item_embedding_dim, item_metadata_dim = get_dimensions(user_embedding,user_metadata,item_embedding,item_metadata)
    model = DropoutNetModel(
        user_embedding_dim = user_embedding_dim,
        user_metadata_dim = user_metadata_dim,
        item_embedding_dim = item_embedding_dim,
        item_metadata_dim = item_metadata_dim
        )
    
    model = load_pytorch_model_from_s3(model, model_key='cold_start_recommendation_model.pt')

    relevance_score = model(
        user_embedding=user_embedding,
        user_metadata=user_metadata,
        item_embedding=item_embedding,
        item_metadata=item_metadata
        )
    
    return relevance_score.detach().numpy()

def get_top_k_plot_recommendations(user_embedding, user_metadata, item_embedding, item_metadata, k):
    relevance_score_for_all_plots = get_rank_of_all_plots__for_user(user_embedding, user_metadata, item_embedding, item_metadata)
    relevance_score_for_all_plots_with_ids = [(r,i) for i,r in enumerate(relevance_score_for_all_plots)]
    relevance_score_top_k = sorted(relevance_score_for_all_plots_with_ids, key=lambda x: x[0], reverse=True)[:k]
    return relevance_score_top_k
    


# if __name__ == '__main__':
#     import torch
#     import numpy as np
#     from common.utils import get_model_config

#     user_embedding_dim, user_metadata_dim, item_embedding_dim, item_metadata_dim = get_model_config()

#     user_embedding = torch.zeros((1, user_embedding_dim))
#     user_metadata = np.random.default_rng().random((1, user_metadata_dim))
#     item_embedding = np.random.default_rng().random((10000, item_embedding_dim))
#     item_metadata = np.random.default_rng().random((10000, item_metadata_dim))

#     user_metadata = torch.tensor(user_metadata, dtype=torch.float32)
#     item_embedding = torch.tensor(item_embedding, dtype=torch.float32)
#     item_metadata = torch.tensor(item_metadata, dtype=torch.float32)



#     print(get_top_k_plot_recommendations(user_embedding, user_metadata, item_embedding, item_metadata, k=10))