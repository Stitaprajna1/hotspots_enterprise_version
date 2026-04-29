from geopy.distance import geodesic
from app.services.recommendation_systems.base import BaseRecommender
import pandas as pd
import logging

class DistanceBasedRecommendations(BaseRecommender):
  
  def recommend(self, request):
    latitude, longitude = request.lat, request.long
    listing_data = pd.read_csv('./data/test_part1.csv')
    user_view = listing_data.copy().dropna(subset=['Latitude','Longitude'])
    user_view['distance_in_km'] = user_view.apply(lambda x: round(geodesic((x['Latitude'], x['Longitude']), (latitude,longitude)).km,2),axis=1)
    user_view_sorted_by_distance = user_view.sort_values(by='distance_in_km')
    user_view_sorted_by_distance['row_id'] = user_view_sorted_by_distance.index
    recommendations = user_view_sorted_by_distance.loc[:,['row_id','distance_in_km']]
    recommendations = recommendations.to_dict(orient='records')
    return recommendations



