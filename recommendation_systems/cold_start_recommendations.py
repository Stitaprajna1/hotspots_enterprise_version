from geopy.distance import geodesic
from geopy.geocoders import Nominatim
import logging


def get_latitude_longitude_for_address(address):
  geolocator = Nominatim(user_agent="my_geocoder_app")
  location = geolocator.geocode(address)
  latitude, longitude = location.latitude, location.longitude
  return latitude, longitude

def recommendation_based_on_distance(latitude, longitude, listing_data):
  user_view = listing_data.copy().dropna(subset=['Latitude','Longitude'])
  user_view['distance'] = user_view.apply(lambda x: round(geodesic((x['Latitude'], x['Longitude']), (latitude,longitude)).km,2),axis=1)
  user_view_sorted_by_distance = user_view.sort_values(by='distance')
  return user_view_sorted_by_distance



