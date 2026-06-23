from django.core.management.base import BaseCommand
import json


class Command(BaseCommand):
    help = 'Run Emo Eyes training (moves training out of the web request)'

    def handle(self, *args, **options):
        try:
            import os
            import cv2
            import numpy as np
            import matplotlib.pyplot as plt
            from tqdm import tqdm
            from sklearn.preprocessing import LabelEncoder
            from tensorflow.keras.utils import to_categorical
            from tensorflow.keras.models import Sequential, Model
            from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Lambda
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input as preprocess_inception
            from tensorflow.keras.applications.xception import Xception, preprocess_input as preprocess_xception
            from django.conf import settings
        except ModuleNotFoundError as exc:
            self.stderr.write(f"Missing dependency: {exc.name}. Install it and retry training.")
            return

        class Load_Datasets():
            def __init__(self, path=None, size_images=(350, 350), gray=False):
                if path is None:
                    path = os.path.join(settings.BASE_DIR, 'media', 'eye reaction last')
                self.path = path
                self.gray = gray
                self.size_images = size_images

            def load_images(self, p):
                images, labels = [], []
                for emotion in tqdm(os.listdir(p)):
                    emotion_path = os.path.join(p, emotion)
                    for img_file in os.listdir(emotion_path):
                        img_path = os.path.join(emotion_path, img_file)
                        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if self.gray else cv2.IMREAD_COLOR)
                        if image is None:
                            continue
                        if not self.gray:
                            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        image = cv2.resize(image, self.size_images)
                        images.append(image)
                        labels.append(emotion)
                return np.array(images), np.array(labels)

            def load_data(self):
                train_x = train_y = test_x = test_y = None
                for file in os.listdir(self.path):
                    if file.lower() == "train":
                        train_x, train_y = self.load_images(os.path.join(self.path, "train"))
                    elif file.lower() == "test":
                        test_x, test_y = self.load_images(os.path.join(self.path, "test"))
                return train_x, train_y, test_x, test_y

        self.stdout.write('Loading dataset...')
        data = Load_Datasets()
        try:
            train_x, train_y, test_x, test_y = data.load_data()
        except FileNotFoundError as e:
            self.stderr.write(str(e))
            return

        encoder = LabelEncoder()
        train_y = encoder.fit_transform(train_y)
        from tensorflow.keras.utils import to_categorical
        train_y = to_categorical(train_y)
        test_y = encoder.transform(test_y)
        test_y = to_categorical(test_y)

        def get_features(pre_model, preprocess_fn, data, width=350, batch_size=16):
            base_model = pre_model(include_top=False, input_shape=(width, width, 3), weights='imagenet')
            inputs = Input((width, width, 3))
            x = Lambda(preprocess_fn)(inputs)
            x = base_model(x)
            x = GlobalAveragePooling2D()(x)
            model = Model(inputs, x)
            return model.predict(data, batch_size=batch_size, verbose=1)

        width = 350
        self.stdout.write('Extracting train features (InceptionV3)...')
        inception_train_features = get_features(InceptionV3, preprocess_inception, train_x, width)
        self.stdout.write('Extracting train features (Xception)...')
        xception_train_features = get_features(Xception, preprocess_xception, train_x, width)
        train_features = np.concatenate([inception_train_features, xception_train_features], axis=1)

        self.stdout.write('Extracting test features (InceptionV3)...')
        inception_test_features = get_features(InceptionV3, preprocess_inception, test_x, width)
        self.stdout.write('Extracting test features (Xception)...')
        xception_test_features = get_features(Xception, preprocess_xception, test_x, width)
        test_features = np.concatenate([inception_test_features, xception_test_features], axis=1)

        self.stdout.write('Training classifier...')
        model = Sequential()
        model.add(Dense(512, activation="relu", input_shape=(train_features.shape[1],)))
        model.add(Dropout(0.4))
        model.add(Dense(256, activation="relu"))
        model.add(Dropout(0.3))
        model.add(Dense(6, activation="softmax"))
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6),
        ]
        history = model.fit(
            train_features,
            train_y,
            validation_data=(test_features, test_y),
            batch_size=16,
            epochs=60,
            callbacks=callbacks,
            verbose=1,
        )

        eval_loss, eval_accuracy = model.evaluate(test_features, test_y, verbose=0)

        model.save(os.path.join(settings.BASE_DIR, 'EmoEyes_Model.h5'))
        media_dir = os.path.join(settings.BASE_DIR, 'media')
        os.makedirs(media_dir, exist_ok=True)

        accuracy_key = 'accuracy' if 'accuracy' in history.history else 'acc'
        final_accuracy = float(history.history[accuracy_key][-1]) if accuracy_key in history.history else 0.0
        final_loss = float(history.history['loss'][-1]) if 'loss' in history.history else 0.0
        val_accuracy_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
        final_val_accuracy = float(history.history[val_accuracy_key][-1]) if val_accuracy_key in history.history else float(eval_accuracy)
        final_val_loss = float(history.history['val_loss'][-1]) if 'val_loss' in history.history else float(eval_loss)

        metrics_path = os.path.join(media_dir, 'training_metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as metrics_file:
            json.dump(
                {
                    'accuracy': round(final_accuracy * 100, 2),
                    'loss': round(final_loss, 4),
                    'val_accuracy': round(final_val_accuracy * 100, 2),
                    'val_loss': round(final_val_loss, 4),
                },
                metrics_file,
                indent=2,
            )

        labels_path = os.path.join(media_dir, 'class_labels.json')
        with open(labels_path, 'w', encoding='utf-8') as labels_file:
            json.dump(encoder.classes_.tolist(), labels_file, indent=2)

        plot_path = os.path.join(media_dir, 'training_plot.png')
        plt.figure(figsize=(8, 4))
        if 'loss' in history.history:
            plt.plot(history.history['loss'], label='Loss')
        if 'val_loss' in history.history:
            plt.plot(history.history['val_loss'], label='Val Loss')
        if accuracy_key in history.history:
            plt.plot(history.history[accuracy_key], label='Accuracy')
        if val_accuracy_key in history.history:
            plt.plot(history.history[val_accuracy_key], label='Val Accuracy')
        plt.title('Training Metrics')
        plt.xlabel('Epoch')
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

        self.stdout.write('Training complete. Model saved to EmoEyes_Model.h5')
