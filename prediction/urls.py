from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict_attrition, name='predict'),
    path('history/', views.prediction_history, name='history'),

    path('login/', views.user_login, name='login'),
    path('logout/', views.user_logout, name='logout'),
    path('register/', views.register, name='register'),
    path('upload-dataset/', views.upload_dataset, name='upload_dataset'),
     

    path('download-pdf/', views.download_pdf, name='download_pdf'),
    
]

