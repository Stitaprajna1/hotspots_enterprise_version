from geopy.distance import geodesic
from app.services.recommendation_systems.base import BaseRecommender
import logging

class DistanceBasedRecommendations(BaseRecommender):

  def recommend(self, request):
    latitude, longitude, listing_data = request.latitude, request.longitude, request.listing_data
    user_view = listing_data.copy().dropna(subset=['Latitude','Longitude'])
    user_view['distance'] = user_view.apply(lambda x: round(geodesic((x['Latitude'], x['Longitude']), (latitude,longitude)).km,2),axis=1)
    user_view_sorted_by_distance = user_view.sort_values(by='distance')
    return user_view_sorted_by_distance



