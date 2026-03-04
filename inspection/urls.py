from django.urls import path
from . import views

urlpatterns = [
    path('dashboard/', views.dashboard, name='dashboard'),
    path('upload/', views.upload_batch, name='upload_batch'),
    path('batch/<int:batch_id>/', views.batch_detail, name='batch_detail'),
    path('inspect/<int:batch_id>/', views.run_inspection, name='run_inspection'),
    path('report/<int:batch_id>/', views.report, name='report'),
    path('live/', views.live_feed, name='live_feed'),
    path('api/process_frame/', views.process_frame, name='process_frame'),
    path('api/recent_logs/', views.recent_logs_api, name='recent_logs_api'),
]
