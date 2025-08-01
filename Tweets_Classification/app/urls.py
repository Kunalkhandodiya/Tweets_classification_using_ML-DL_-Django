from django.contrib import admin
from django.urls import path
from app import views


urlpatterns = [
    path("",views.home, name="home"),
    # path("1/",views.home1, name="home1")
]