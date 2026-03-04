from django.db import models
import os

class Batch(models.Model):
    uploaded_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Batch {self.id} - {self.uploaded_at.strftime('%Y-%m-%d %H:%M')}"

class InspectionImage(models.Model):
    DEFECT_CHOICES = [
        ('None', 'None'),
        ('Scratch', 'Scratch'),
        ('Dent', 'Dent'),
        ('Crack', 'Crack'),
        ('Discoloration', 'Discoloration'),
    ]
    
    batch = models.ForeignKey(Batch, on_delete=models.CASCADE, related_name='images')
    image = models.ImageField(upload_to='inspection_images/')
    is_defective = models.BooleanField(null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)
    defect_type = models.CharField(max_length=50, choices=DEFECT_CHOICES, default='None')
    processed = models.BooleanField(default=False)

    def __str__(self):
        return f"Image {self.id} - {self.defect_type}"

class LiveDetectionLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    is_defective = models.BooleanField()
    confidence = models.FloatField()
    defect_type = models.CharField(max_length=50)

    def __str__(self):
        status = "Defective" if self.is_defective else "Good"
        return f"Live Log {self.id} - {status} at {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
