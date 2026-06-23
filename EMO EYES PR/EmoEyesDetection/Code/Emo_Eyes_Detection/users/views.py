from django.shortcuts import render, HttpResponse
from django.contrib import messages
import base64
import json
import os

import Emo_Eyes_Detection

from .forms import UserRegistrationForm
from .models import UserRegistrationModel

_PREDICT_COMPONENTS = None


# Create your views here.

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})



def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

def training(request):
    """Show latest training results and optionally trigger background training."""
    import subprocess
    import sys
    from django.conf import settings

    context = {}
    metrics_path = os.path.join(settings.BASE_DIR, 'media', 'training_metrics.json')
    plot_path = os.path.join(settings.BASE_DIR, 'media', 'training_plot.png')

    if request.method == 'POST':
        try:
            manage_py = os.path.join(settings.BASE_DIR, 'manage.py')
            cmd = [sys.executable, manage_py, 'train_emeyes']
            subprocess.Popen(cmd)
            context['info'] = 'Training started in background. Refresh this page after completion.'
            messages.success(request, 'Training started in background.')
        except Exception as e:
            messages.error(request, f'Failed to start training: {e}')
            context['error'] = str(e)

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r', encoding='utf-8') as metrics_file:
                metrics = json.load(metrics_file)
            context['accuracy'] = metrics.get('accuracy')
            context['loss'] = metrics.get('loss')
        except (OSError, ValueError) as e:
            context['error'] = f'Could not read training metrics: {e}'

    if os.path.exists(plot_path):
        try:
            with open(plot_path, 'rb') as plot_file:
                context['plot'] = base64.b64encode(plot_file.read()).decode('utf-8')
        except OSError as e:
            context['error'] = f'Could not read training plot: {e}'

    return render(request, 'users/training.html', context)

def prediction(request):
    context = {}

    if request.method == 'POST' and request.FILES.get('image'):
        try:
            import os
            import contextlib
            import cv2
            import numpy as np
            from django.core.files.storage import FileSystemStorage
            from django.conf import settings
            from tensorflow.keras.models import load_model
            from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input as preprocess_inception
            from tensorflow.keras.applications.xception import Xception, preprocess_input as preprocess_xception
            from tensorflow.keras.layers import GlobalAveragePooling2D, Input, Lambda
            from tensorflow.keras.models import Model
            from tensorflow.keras.utils import disable_interactive_logging
            from PIL import Image
            import base64
            from io import BytesIO
        except ModuleNotFoundError as exc:
            messages.error(request, f"Missing dependency: {exc.name}. Install it and retry prediction.")
            context['error'] = f"Missing dependency: {exc.name}"
            return render(request, 'users/predictForm.html', context)

        # Save uploaded image
        image_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        image_path = fs.path(filename)

        # Load and preprocess image
        img = cv2.imread(image_path)
        img = cv2.resize(img, (350, 350))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = np.array(img_rgb).astype('float32')
        img_array = np.expand_dims(img_array, axis=0)

        try:
            def get_predict_components():
                global _PREDICT_COMPONENTS
                if _PREDICT_COMPONENTS is not None:
                    return _PREDICT_COMPONENTS

                base_model_inception = InceptionV3(weights='imagenet', include_top=False, input_shape=(350, 350, 3))
                input_tensor_inc = Input(shape=(350, 350, 3))
                x_inc = Lambda(preprocess_inception)(input_tensor_inc)
                x_inc = base_model_inception(x_inc)
                x_inc = GlobalAveragePooling2D()(x_inc)
                model_inception = Model(input_tensor_inc, x_inc)

                base_model_xception = Xception(weights='imagenet', include_top=False, input_shape=(350, 350, 3))
                input_tensor_xcep = Input(shape=(350, 350, 3))
                x_xcep = Lambda(preprocess_xception)(input_tensor_xcep)
                x_xcep = base_model_xception(x_xcep)
                x_xcep = GlobalAveragePooling2D()(x_xcep)
                model_xception = Model(input_tensor_xcep, x_xcep)

                classifier = load_model(os.path.join(settings.BASE_DIR, 'EmoEyes_Model.h5'))
                labels_path = os.path.join(settings.BASE_DIR, 'media', 'class_labels.json')
                if os.path.exists(labels_path):
                    with open(labels_path, 'r', encoding='utf-8') as f:
                        class_labels = json.load(f)
                else:
                    class_labels = ['anger', 'disgust', 'fear', 'happy', 'sad', 'surprise']

                _PREDICT_COMPONENTS = (model_inception, model_xception, classifier, class_labels)
                return _PREDICT_COMPONENTS

            # Prevent Keras progress output from writing to an invalid stream on Windows.
            disable_interactive_logging()
            try:
                from keras.src.utils import io_utils as keras_io_utils
                keras_io_utils.print_msg = lambda *args, **kwargs: None
            except Exception:
                pass
            try:
                from tensorflow.keras.utils import io_utils as tf_io_utils
                tf_io_utils.print_msg = lambda *args, **kwargs: None
            except Exception:
                pass

            with open(os.devnull, 'w', encoding='utf-8') as devnull, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                model_inception, model_xception, model, class_labels = get_predict_components()
                features_inception = model_inception.predict(img_array, verbose=0)

                features_xception = model_xception.predict(img_array, verbose=0)

                # Combine features
                combined_features = np.concatenate([features_inception, features_xception], axis=1)

                # Make prediction
                predictions = model.predict(combined_features, verbose=0)
        except Exception as exc:
            messages.error(request, f"Prediction failed: {exc}")
            context['error'] = f"Prediction failed: {exc}"
            return render(request, 'users/predictForm.html', context)
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class])

        result = class_labels[predicted_class]
        if confidence < 0.45:
            result = "uncertain"

        # Encode image to display
        pil_img = Image.open(image_path)
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode()

        context = {
            'result': result,
            'image': image_base64,
            'confidence': round(confidence * 100, 2),
        }

    return render(request, 'users/predictForm.html', context)




