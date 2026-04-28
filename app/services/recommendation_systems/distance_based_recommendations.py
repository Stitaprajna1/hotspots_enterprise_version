from geopy.distance import geodesic
from app.services.recommendation_systems.base import BaseRecommender
import pandas as pd
import logging

class DistanceBasedRecommendations(BaseRecommender):
  listing_data = pd.read_csv('./data/test_part1.csv')
  def recommend(self, request):
    latitude, longitude, listing_data = request.latitude, request.longitude
    user_view = listing_data.copy().dropna(subset=['Latitude','Longitude'])
    user_view['distance'] = user_view.apply(lambda x: round(geodesic((x['Latitude'], x['Longitude']), (latitude,longitude)).km,2),axis=1)
    user_view_sorted_by_distance = user_view.sort_values(by='distance')
    return user_view_sorted_by_distance



