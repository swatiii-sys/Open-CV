#!/usr/bin/env python
# coding: utf-8

# In[29]:


import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
import tensorflow_hub as hub


# In[30]:


PATH = os.path.join('my_data')


# In[31]:


PATH


# In[32]:


os.listdir(PATH)


# In[33]:


swati_images = os.path.join(PATH,'swati')
vanshree_images = os.path.join(PATH,'vanshree')


# In[34]:


swati_images


# In[35]:


vanshree_images


# In[36]:


num_swati_img = len(os.listdir(swati_images))
num_vanshree_img = len(os.listdir(vanshree_images))
print("Numbers of Swati Images: ",num_swati_img)
print("Numbers of Vanshree Images: ",num_vanshree_img)


# In[37]:


total_images = num_swati_img+num_vanshree_img
print("Total Numbers of Images: ",total_images)


# In[38]:


import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array


# In[39]:


load_img('my_data/swati/swati_c10.jpg')


# In[40]:


load_img('my_data/vanshree/vanshree61.jpg')


# In[41]:


batch_size = 32
img_height = 224
img_width = 224


# In[42]:


train_ds = tf.keras.utils.image_dataset_from_directory(
  PATH,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)


# In[43]:


val_ds = tf.keras.utils.image_dataset_from_directory(
  PATH,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)


# In[44]:


class_names = train_ds.class_names
print(class_names)


# In[45]:


sample_img , labels = next(iter(train_ds))


# In[46]:


sample_img


# In[47]:


labels


# In[48]:


plt.imshow(sample_img[2].numpy().astype("uint8"))
plt.grid(False)
plt.xticks([])
plt.yticks([])
plt.show()


# In[49]:


import matplotlib.pyplot as plt

plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
  for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(class_names[labels[i]])
    plt.axis("off")


# In[50]:


from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential


# In[51]:


AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(100).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


# In[52]:


data_augmentation = keras.Sequential(
  [
    layers.RandomFlip("horizontal",
                      input_shape=(img_height,
                                  img_width,
                                  3)),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
  ]
)


# In[53]:


plt.figure(figsize=(10, 10))
for images, _ in train_ds.take(1):
  for i in range(9):
    augmented_images = data_augmentation(images)
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(augmented_images[0].numpy().astype("uint8"))
    plt.axis("off")


# In[54]:


import keras
base_model = keras.applications.MobileNetV3Large(input_shape=(224, 224, 3), 
                                                 include_top=False, 
                                                 pooling='avg')


# In[55]:


base_model.summary()


# In[56]:


base_model.trainable = False


# In[57]:


from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.models import Model
x = Dense(1024, 'relu')(base_model.output)
x = Dropout(0.5)(x)
x = Dense(256, 'relu')(x)
x = Dropout(0.2)(x)
x = Dense(64, 'relu')(x)

out = Dense(1, 'sigmoid')(x)
model = Model(inputs=base_model.input, outputs=out)
model.summary()


# In[58]:


base_learning_rate = 0.0001
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=base_learning_rate),
              loss=tf.keras.losses.BinaryCrossentropy(),
              metrics=[tf.keras.metrics.BinaryAccuracy(threshold=0.5, name='accuracy')])


# In[59]:


initial_epochs = 50
history = model.fit(train_ds,
                    epochs=initial_epochs,
                    validation_data=val_ds)


# In[60]:


acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(initial_epochs)

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()


# In[61]:


test = load_img('my_data/swati/swati_c12.jpg',target_size=(img_width,img_height))
test


# In[62]:


test_array = img_to_array(test)
test_array.shape


# In[63]:


test_array = test_array.reshape(1,224,224,3)
test_array.shape


# In[64]:


prediction = model.predict(test_array)


# In[65]:


prediction


# In[66]:


prediction.round(3)


# In[67]:


prediction[0]


# In[68]:


prediction[0][0]


# In[69]:


prediction[0][0].round()


# In[70]:


int(prediction[0][0].round())


# In[71]:


class_names[int(prediction[0][0].round())]


# In[74]:


class_name = ['Swati','Vanshree']
#testing cascad
import cv2
import numpy as np
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
font = cv2.FONT_HERSHEY_SIMPLEX
# To capture video from webcam. 
cap = cv2.VideoCapture(0)
# To use a video file as input 
# cap = cv2.VideoCapture('filename.mp4')
while True:
    # Read the frame
    _, img = cap.read()

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    test = img
    test = cv2.resize(test,(224,224))
    #test = test/255.0
    test = test.reshape(1,224,224,3)
    #iden = []
    pred = model.predict(test)
    #print(pred[0][0])
    #print(iden)
    

    # Detect the faces
    faces = face_cascade.detectMultiScale(gray, 1.4, 5)
    #print(faces.shape)
    # Draw the rectangle around each face
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img, str(class_name[int(pred[0][0].round())]), (x+5,y-5), font, 1, (255,0,0), 4)

    # Display
    cv2.imshow('img', img)

    # Stop if escape key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
# Release the VideoCapture object
cap.release()
cv2.destroyAllWindows()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




