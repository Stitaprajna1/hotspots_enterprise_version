from geopy.geocoders import Nominatim

def get_latitude_longitude_for_address(address):
  geolocator = Nominatim(user_agent="my_geocoder_app")
  location = geolocator.geocode(address)
  latitude, longitude = location.latitude, location.longitude
  return latitude, longitude