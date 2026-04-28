from abc import ABC, abstractclassmethod


class BaseRecommender(ABC):
    @abstractclassmethod
    def recommend(self, request):
        pass