from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from .models import Batch, InspectionImage
from django.core.files.storage import FileSystemStorage
import random
import time
import base64
from .vit_inference import predict_frame

@login_required
def dashboard(request):
    batches = Batch.objects.all().order_by('-uploaded_at')
    
    # Calculate some global stats
    total_images = InspectionImage.objects.count()
    defective_images = InspectionImage.objects.filter(is_defective=True).count()
    good_images = InspectionImage.objects.filter(is_defective=False).count()
    processed_images = InspectionImage.objects.filter(processed=True).count()
    
    # Avoid division by zero
    defect_rate = round((defective_images / total_images * 100) if total_images > 0 else 0, 1)

    context = {
        'batches': batches,
        'total_images': total_images,
        'defective_images': defective_images,
        'good_images': good_images,
        'processed_images': processed_images,
        'defect_rate': defect_rate
    }
    return render(request, 'inspection/dashboard.html', context)

@login_required
def upload_batch(request):
    if request.method == 'POST' and request.FILES.getlist('images'):
        images = request.FILES.getlist('images')
        batch = Batch.objects.create()
        for img in images:
            inspection_img = InspectionImage.objects.create(batch=batch, image=img)
            
            try:
                # Read from saved file
                with open(inspection_img.image.path, "rb") as image_file:
                    base64_encoded = base64.b64encode(image_file.read()).decode('utf-8')
                
                label, confidence, error_msg = predict_frame(base64_encoded)
                
                if label is not None:
                    is_defective = (label == 'Bad' and confidence > 0.8)
                    inspection_img.is_defective = is_defective
                    inspection_img.confidence = confidence
                    inspection_img.defect_type = 'Defective' if is_defective else 'None'
                    inspection_img.processed = True
                    inspection_img.save()
                else:
                    print(f"Prediction failed for {img.name}: {error_msg}")
            except Exception as e:
                print(f"Error processing image {img.name}: {e}")
                
        return redirect('batch_detail', batch_id=batch.id)
    return render(request, 'inspection/upload.html')

@login_required
def batch_detail(request, batch_id):
    batch = get_object_or_404(Batch, id=batch_id)
    images = batch.images.all()
    
    # Calculate stats
    total = images.count()
    processed = images.filter(processed=True).count()
    defective = images.filter(is_defective=True).count()
    good = images.filter(is_defective=False).count()
    
    defective_images = images.filter(is_defective=True)
    good_images = images.filter(is_defective=False)
    
    context = {
        'batch': batch,
        'images': images,
        'total': total,
        'processed': processed,
        'defective': defective,
        'good': good,
        'defective_images': defective_images,
        'good_images': good_images
    }
    return render(request, 'inspection/batch_detail.html', context)

@login_required
def run_inspection(request, batch_id):
    batch = get_object_or_404(Batch, id=batch_id)
    images = batch.images.filter(processed=False)
    
    for img in images:
        # Simulate ML Inference
        is_defective = random.choice([True, False])
        img.is_defective = is_defective
        img.confidence = random.uniform(0.85, 0.99)
        
        if is_defective:
            img.defect_type = random.choice(['Scratch', 'Dent', 'Crack', 'Discoloration'])
        else:
            img.defect_type = 'None'
            
        img.processed = True
        img.save()
        
    return redirect('batch_detail', batch_id=batch.id)

@login_required
def report(request, batch_id):
    batch = get_object_or_404(Batch, id=batch_id)
    images = batch.images.all()
    # Placeholder for report logic
    return render(request, 'inspection/report.html', {'batch': batch})

import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import LiveDetectionLog

@login_required
def live_feed(request):
    return render(request, 'inspection/live_inspection.html')

@csrf_exempt
@login_required
def process_frame(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            image_data = data.get('image')
            bg_data = data.get('background')
            
            if not image_data:
                return JsonResponse({'error': 'No image data provided'}, status=400)
            
            # --- Robust Object Presence Check via Background Subtraction ---
            if bg_data:
                try:
                    import cv2
                    import numpy as np
                    import base64
                    
                    def decode_b64_img(b64_str):
                        s = b64_str.split(',')[1] if b64_str.startswith('data:image') else b64_str
                        nparr = np.frombuffer(base64.b64decode(s), np.uint8)
                        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    curr_frame = decode_b64_img(image_data)
                    bg_frame = decode_b64_img(bg_data)
                    
                    if curr_frame is not None and bg_frame is not None:
                        # Convert to grayscale
                        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                        bg_gray = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2GRAY)
                        
                        # Apply heavy Gaussian blur to ignore slight camera noise/lighting shifts
                        curr_blur = cv2.GaussianBlur(curr_gray, (21, 21), 0)
                        bg_blur = cv2.GaussianBlur(bg_gray, (21, 21), 0)
                        
                        # Calculate absolute difference
                        diff = cv2.absdiff(bg_blur, curr_blur)
                        
                        # Threshold the difference (pixels that changed by > 25 out of 255)
                        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                        
                        # Dilate the thresholded image to fill in holes
                        thresh = cv2.dilate(thresh, None, iterations=2)
                        
                        # Count the number of changed pixels
                        non_zero_pixels = np.count_nonzero(thresh)
                        total_pixels = thresh.shape[0] * thresh.shape[1]
                        changed_ratio = non_zero_pixels / total_pixels
                        
                        # Emptiness check: If less than ~4% of the camera view changed
                        if changed_ratio < 0.04:
                            return JsonResponse({
                                'status': 'no_item',
                                'message': 'No item detected in scan area'
                            })
                except Exception as e:
                    print(f"Background subtraction error: {e}")
                    pass # Fallback to predicting if it fails
            
            # Predict using ViT Model
            label, confidence, error_msg = predict_frame(image_data)
            
            if label is None:
                return JsonResponse({'error': f'Prediction failed: {error_msg}'}, status=500)
                
            # Only classify as defective if confidence is very high
            # In the original live_detection script, they only trusted confidence > 0.8
            is_defective = (label == 'Bad' and confidence > 0.8)
            
            # Since our model just outputs Good/Bad, we'll assign a generic defect type if Bad
            defect_type = 'Defective' if is_defective else 'None'
            
            # Save to Database only if defective
            log_id = None
            timestamp = None
            if is_defective:
                log_entry = LiveDetectionLog.objects.create(
                    is_defective=is_defective,
                    confidence=confidence,
                    defect_type=defect_type
                )
                log_id = log_entry.id
                timestamp = log_entry.timestamp.strftime('%H:%M:%S')
            
            return JsonResponse({
                'is_defective': is_defective,
                'defect_type': defect_type,
                'confidence': confidence,
                'log_id': log_id,
                'timestamp': timestamp
            })
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
            
    return JsonResponse({'error': 'Invalid request method'}, status=400)

@login_required
def recent_logs_api(request):
    logs = LiveDetectionLog.objects.all().order_by('-timestamp')[:10]
    data = [{
        'id': log.id,
        'timestamp': log.timestamp.strftime('%H:%M:%S'),
        'is_defective': log.is_defective,
        'defect_type': log.defect_type,
        'confidence': log.confidence
    } for log in logs]
    return JsonResponse({'logs': data})


