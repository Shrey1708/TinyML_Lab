# TinyML Lab 1: Explained Simply

Here is what happens in each code block of the lab. Think of this whole project like building a tiny robot, teaching it a number game with flashcards, shrinking its brain down to fit on a watch, and then testing it out.

---

### Code Block 1

```python
try:
    # %tensorflow_version only exists in Colab.
    %tensorflow_version 2.x
except Exception:
    pass
```

**How to think about this:**  
Imagine you ask for a specific toy from the top shelf. If it's there, great. If nobody knows what toy you're talking about, you don't worry about it—you just keep playing with the toys you already have.

That is all this code is doing. It asks Google Colab to turn on TensorFlow version 2. If you run this on your own computer or somewhere that doesn't understand that command, Python would usually get confused and crash. The `try / except` just tells Python: *"Give it a try, but if it doesn't work, don't crash—just move on."*

---

### Code Block 2

```python
import tensorflow as tf
import numpy as np
import pathlib

# Build a simple dense layer model representing y = 2x + 3
my_layer = tf.keras.layers.Dense(units=1, input_shape=[1])
model = tf.keras.Sequential([my_layer])

# Compile model using SGD and MSE
model.compile(optimizer='sgd', loss='mean_squared_error')

# Training data samples
xs = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
ys = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], dtype=float)
```

**How to think about this:**  
Here we bring out our tools and set up a guessing game.

First, we build a baby robot brain. It's the simplest brain possible—just one single neuron that takes in one number and spits out one number.

Next, we tell the robot how to learn:
* Whenever you guess, check how far off you were from the real answer (`loss`).
* Then adjust your guess a little bit so you do better next time (`optimizer`).

Finally, we make some flashcards for it to study:
* When I show you **-1**, the answer is **1**.
* When I show you **0**, the answer is **3**.
* When I show you **1**, the answer is **5**.
* When I show you **2**, the answer is **7**.
* When I show you **3**, the answer is **9**.
* When I show you **4**, the answer is **11**.

The secret pattern is double the number and add 3 ($y = 2x + 3$). But we don't tell the robot that rule. We want it to figure it out purely from looking at the cards.

---

### Code Block 3

```python
# Train the model for 500 epochs
model.fit(xs, ys, epochs=500, verbose=1)
print(model.predict(np.array([[10.0]]))) # Convert list to NumPy array
```

**How to think about this:**  
Now we sit the robot down and make it practice.

`model.fit` makes it look through those flashcards 500 times in a row. At first, the robot makes totally wild guesses. But every time it gets one wrong, it adjusts itself. By the 500th time, it has quietly figured out the secret pattern.

Then we give it a test on a card it has never seen before: **10**.

The robot remembers the rule (double the number and add 3), so for 10 it should say 23. And when you run this, it prints out a number right around 23 (like 22.99).

---

### Code Block 4

```python
print("Here are the parameters that the model learned: {}".format(my_layer.get_weights()))
```

**How to think about this:**  
Here we open up the robot's brain to see what it actually learned.

It prints out two numbers:
* A multiplier close to **2.0** (the weight)
* An addition number close to **3.0** (the bias)

This proves the robot really did figure out the rule $y = 2x + 3$ completely on its own, without us ever typing the formula into the code.

---

### Code Block 5

```python
export_dir = 'saved_TF_model/model1'
tf.saved_model.save(model, export_dir)
```

**How to think about this:**  
We don't want the robot to forget everything it just spent 500 rounds learning.

So we save its trained brain into a folder on the computer called `saved_TF_model/model1`. It's just like saving your game before you shut down the console, so you don't have to start over from scratch next time.

---

### Code Block 6

```python
# Convert the model.
converter = tf.lite.TFLiteConverter.from_saved_model(export_dir)  # instantiating the converter object
tflite_model = converter.convert()                                 # converting TF model to TF Lite model
```

**How to think about this:**  
Right now, the robot's brain is big and heavy. Regular AI models are designed for big computers and servers, not small gadgets.

If you want this brain to fit inside a smartwatch, a toy, or a tiny sensor, you need to shrink it down.

This block uses the **TFLite Converter**, which acts like a shrinking machine. It cuts away all the extra computer bloat and simplifies the model so it can run on tiny hardware with barely any memory.

---

### Code Block 7

```python
tflite_model_file = pathlib.Path('model.tflite')

print("Size of TensorFlow Lite Model in bytes:", tflite_model_file.write_bytes(tflite_model)) # output - no. of bytes of model
```

**How to think about this:**  
Now we take that shrunk-down brain and save it as a single file called `model.tflite`.

When we write it to the disk, it prints out how heavy the file is. It turns out to be only around 2,000 to 3,000 bytes. That is so tiny it could easily fit on a microchip the size of your fingernail.

---

### Code Block 8

```python
# load TFLite model and allocate tensors.
interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()

# Get input and output tensors - to run inference
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print(input_details)
print(output_details)
```

**How to think about this:**  
We want to test our shrunk brain, but we don't have an actual microchip board plugged in right now.

So we use something called an **Interpreter** to pretend to be the tiny chip.

1. `allocate_tensors()`: Tells the interpreter to clear some desk space in memory so it has room to do its math.
2. `get_input_details()`: Shows us where the mail slot is to drop in our question, and what kind of number it expects.
3. `get_output_details()`: Shows us where the tray is where the answer will come out.

Printing these gives us the exact slot numbers (indices) so we know where to send and read our data.

---

### Code Block 9

```python
to_predict = np.array([[10.0]], dtype=np.float32) # based on 'shape' value in input details
print("value to predict:", to_predict)

# setting the 'to_predict' value at the appropriate index location of input tensor
interpreter.set_tensor(input_details[0]['index'], to_predict)

# running inference on 'to_predict' value
interpreter.invoke()

# read the result that is stored at the appropriate index location of output tensor
tflite_results = interpreter.get_tensor(output_details[0]['index'])
print("predicted value:", tflite_results)
```

**How to think about this:**  
Now we take our shrunk brain for a test run:

1. We write the number **10.0** on a piece of paper formatted just how the model likes it (`float32`).
2. We drop it into the input mail slot (`set_tensor`).
3. We tell the model to calculate the answer (`invoke()`).
4. We check the output tray and pick up the result (`get_tensor`).

It prints out roughly **23.0**. That shows that even after shrinking the brain down to fit on a microchip, it didn't lose any of its smarts.

---

### Code Block 10

```python
# TODO

to_predict = np.array([[5.5]], dtype=np.float32) # based on 'shape' value in input details
print("value to predict:", to_predict)

# setting the 'to_predict' value at the appropriate index location of input tensor
interpreter.set_tensor(input_details[0]['index'], to_predict)

# running inference on 'to_predict' value
interpreter.invoke()

# read the result that is stored at the appropriate index location of output tensor
tflite_results = interpreter.get_tensor(output_details[0]['index'])
print("predicted value:", tflite_results)
```

**How to think about this:**  
This is the challenge question at the end of the lab. It tests whether our shrunk model can handle decimal numbers too, not just whole numbers.

We feed in **5.5** through the input slot and run it.

If you do the math:
* Double 5.5 is 11.
* Add 3 is 14.

The model outputs **14.0**, proving it handles decimals just as easily as whole numbers.
