from app.services.recommendation_systems.distance_based_recommendations import DistanceBasedRecommendations

class Recommendations:
    def __init__(self):
        self.distance_based_recommender = DistanceBasedRecommendations()
    
    def recommend(self, request):
        recommendations = self.distance_based_recommender.recommend(request)
        return {'recommendations': recommendations}