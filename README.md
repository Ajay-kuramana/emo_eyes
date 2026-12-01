# Emo Eyes
🔷 1️⃣ Backend Technologies
🐍 Python
Main programming language.
Used for:
Writing Django backend
Writing ML training code
Handling image processing
Model prediction logic
🌐 Django (Web Framework)

Role in your project:

Handles routing (URLs)
Manages users (login, register)
Connects frontend with ML model
Stores data in database
Renders HTML templates
What Django does in Emo Eyes:
User uploads eye image
Django view receives image
Calls ML model
Returns predicted emotion
Displays result in webpage

So Django = Bridge between user interface and ML model

🗄 SQLite Database
Default Django database
File: db.sqlite3
Stores:
User accounts
Uploaded image info
Training records (if any stored)

Why SQLite?

Lightweight
No server setup needed
Good for academic projects
🔷 2️⃣ Machine Learning / Deep Learning Stack

python version is: 3.10.8
This is the core of your project 💡

🤖 TensorFlow & Keras

TensorFlow = Deep learning framework
Keras = High-level API inside TensorFlow

Used for:

Building CNN model
Transfer learning
Training on eye images
Saving model (.h5 file)
Loading model for prediction
🧠 Transfer Learning

You used:

1️⃣ InceptionV3
Pretrained on ImageNet
Already knows general image features
You fine-tuned it for emotion detection
2️⃣ Xception
Advanced CNN architecture
Uses depthwise separable convolutions
Faster and efficient
Supporting ML Libraries
📊 NumPy
Used for numerical operations
Image arrays manipulation
Converting image → matrix
🔤 scikit-learn (LabelEncoder)
Converts emotion labels into numbers
Example:
Happy → 0
Sad → 1
Angry → 2

Model understands only numbers, not text.

📷 OpenCV (cv2)
Reads images
Resizes eye images
Converts color formats
Preprocess before feeding into model
🖼 Pillow (PIL)
Image handling inside Django
Used when receiving uploaded images
📈 Matplotlib
Plotting:
Accuracy graph
Loss graph

Used during training phase.

⏳ tqdm
Shows progress bar during training
Makes training process visual in terminal
🔷 4️⃣ Frontend Technologies
🧾 HTML

Structure of pages:

Login page
Upload page
Result page
🎨 CSS
Styling
Layout
Colors
⚡ JavaScript
UI interactions
Form validation
Dynamic effects
🧩 Django Templates

Files like:

base.html
userbase.html
index.html

5️⃣ UI Libraries Used
🎨 Bootstrap 4
Responsive design
Forms
Buttons
Layout grid
🟢 jQuery
Simplifies JavaScript
DOM manipulation
Event handling
⭐ Font Awesome
Icons used in UI
🎬 Other UI Effects
AOS (Animation on Scroll)
Swiper (Sliders)
GLightbox (Image popups)
Isotope (Filtering layouts)

These improve UI/UX.

🔷 6️⃣ How Everything Works Together (Full Flow)

Let me explain complete system architecture clearly:

User uploads eye image
        ↓
Django View receives file
        ↓
OpenCV preprocesses image
        ↓
TensorFlow model predicts emotion
        ↓
LabelEncoder converts number → emotion name
        ↓
Django sends result to template
        ↓
User sees predicted emotion on webpage

That is your full system pipeline.


