import torch
import torch.nn as nn

class DropoutNetModel(nn.Module):
    def __init__(self, user_embedding_dim, item_embedding_dim, user_metadata_dim, item_metadata_dim):
        super().__init__()
        self.relu = nn.ReLU()

        self.user_embedding_network = nn.Sequential(
            nn.Linear(user_embedding_dim, 32),
            self.relu(),
            nn.Linear(32, 16),
            nn.relu()
        )
        
        self.user_metadata_network = nn.Sequential(
            nn.Linear(user_metadata_dim, 16),
            self.relu,
            nn.Linear(16,8),
            self.relu
        )
        
        self.item_embedding_network = nn.Sequential(
            nn.Linear(item_embedding_dim, 32),
            self.relu,
            nn.Linear(32,16),
            self.relu
        )

        self.item_metadata_network = nn.Sequential(
            nn.Linear(item_metadata_dim, 16),
            self.relu,
            nn.Linear(16, 8),
            self.relu
        )

        # 16 + 8 = 24
        self.user_network = nn.Sequential(
            nn.Linear(24, 12),
            self.relu,
            nn.Linear(12, 6),
            self.relu
        )

        # 16 + 8 = 24
        self.items_network = nn.Sequential(
            nn.Linear(24, 12),
            self.relu,
            nn.Linear(12, 6),
            self.relu
        )
        
        # # 6 + 6 = 12
        # self.user_item_network = nn.Sequential(
        #     nn.Linear(12, 6),
        #     self.relu,
        #     nn.Linear(6, 3),
        #     self.relu,
        #     nn.Linear(3, 1)
        # )
        
    
    def forward(self, item_embedding, item_metadata, user_metadata, user_embedding):
        # user
        user_embedding_in_latent_space = self.user_embedding_network(user_embedding)
        user_metadata_in_latent_space = self.user_metadata_network(user_metadata)

        # item
        item_embedding_in_latent_space = self.item_embedding_network(item_embedding)
        item_metadata_in_latent_space = self.item_metadata_network(item_metadata)

        # combined latent space
        combined_user_latent_space = torch.cat((user_embedding_in_latent_space, user_metadata_in_latent_space), dim=-1)
        combined_item_latent_space = torch.cat((item_embedding_in_latent_space, item_metadata_in_latent_space), dim=-1)

        user_vector = self.user_network(combined_user_latent_space)
        item_vector = self.items_network(combined_item_latent_space)

        relevance_score = torch.dot(user_vector, item_vector)
        # combined_user_item_vector = torch.cat((user_vector, item_vector), dim=-1)
        # relevance_score = self.user_item_network(combined_user_item_vector)

        return relevance_score