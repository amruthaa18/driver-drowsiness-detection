# Driver Drowsiness Detection

This is a project I built to detect when a driver's eyes have been closed for too long, so it can raise an alert before something dangerous happens. It's a pretty common real-world safety problem, especially for long-distance drivers, night shift drivers, truckers, etc., and I wanted to actually build something that works rather than just read about it.

The core idea is simple: feed the model an image of an eye, it tells you if the eye is open or closed, and if it stays closed across enough consecutive frames, the system flags it as drowsiness and triggers an alert. Under the hood it's a CNN with CBAM (Convolutional Block Attention Module) added in, trained on the MRL Eye Dataset.

## Two models, only one trained so far

While working on this I ended up writing two different architectures.

The first one is a small, lightweight CNN. This is the one I actually trained all the way through, tested on a held-out test set, and got real numbers from. It's defined as `build_lightweight_model` inside `src/model.py`, and it's the one `quickstart.py` uses by default.

The second one is a heavier setup — EfficientNetB3 as the backbone, CBAM attention again, a BiLSTM on top for looking at sequences of frames instead of single images, and two separate branches, one for the eye crop and one for the full face. This is `build_mmaba_model` in the same file. I wrote the whole architecture out and it builds fine, but I haven't had the time or compute to actually train it end to end yet. So I want to be upfront about that — it's there in the code, it's not vaporware, but there are no real performance numbers for it yet. If I get around to training it later I'll update this section.

So everywhere below, when I talk about accuracy, training time, etc., that's all about the lightweight model, since that's the only one with actual trained results right now.

## Results

I trained on 20,000 images pulled from the MRL Eye Dataset — 10,000 open eye images and 10,000 closed eye images, kept balanced on purpose so the model doesn't just learn to predict one class more often. Training ran for 60 epochs, though it stopped early around epoch 49 because validation AUC wasn't improving anymore, and the final model actually uses the weights from epoch 37, since that's where validation AUC peaked at 0.985 before things started getting a bit noisy.

On the test set:

- Accuracy: 93.13%
- AUC: 0.982
- Precision and recall both around 0.93

The model itself is small, about 1.82 MB with 478,240 parameters, which means it runs comfortably on a normal laptop CPU without needing a GPU. I also converted it to TFLite afterward, which brought the size down to 0.5 MB, mainly so it could be used in a lighter or embedded setup later if needed. The whole training process took around 2.5 hours on CPU, which felt slow at times but was manageable since I let it run in the background.

## Dataset

I used the MRL Eye Dataset, which has about 85,000 eye images collected from real drivers under different lighting conditions, with and without glasses, day and night, etc. You can grab it here: http://mrl.cs.vsb.cz/data/eyedataset/

I didn't include the dataset in this repo since it's a few hundred MB and GitHub really doesn't like files that large. If you want to run this yourself, download it from the link above and extract it into `data/mrl_eye/` so the folder structure matches what `dataset.py` expects.

## How to actually run this

First set up a virtual environment and install the requirements:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

To train the model yourself once you have the dataset downloaded:

```
python quickstart.py --dataset data/mrl_eye/mrlEyes_2018_01 --epochs 60
```

To run live detection using your webcam:

```
python detect.py
```

Or if you'd rather run it on a video file instead of a live camera feed:

```
python detect.py --video path/to/video.mp4 --log-csv --record
```

There's also a simple Streamlit dashboard if you want something more visual than a terminal window:

```
streamlit run dashboard.py
```

## What's actually in this repo

`src/model.py` has the CBAM attention block plus both model architectures, the lightweight one and MMABA. `src/dataset.py` handles loading and preprocessing the MRL dataset into something the model can train on. `src/train.py` is the actual training loop with callbacks and the TFLite export step, and `src/evaluate.py` is what runs the test set evaluation and prints out the final metrics.

`utils/features.py` has the eye aspect ratio (EAR), mouth aspect ratio (MAR), and head pose calculations, which are used alongside the model predictions to make the drowsiness decision more robust. `utils/alerts.py` handles the actual alert logic, sounds, and on-screen warnings once drowsiness is detected.

`detect.py` is the main script that ties everything together for webcam or video input, and `dashboard.py` is the Streamlit-based UI version of the same thing.

The `data/` folder and the larger saved model files aren't pushed to this repo since they're too big for git. The small TFLite model is kept though, since at 0.5 MB it's not a problem.

## A bug I ran into while testing

After training, when I tried to load the saved model back in for evaluation, I kept hitting this error:

```
ValueError: Unknown layer: 'CBAMBlock'
```

Took me a bit to figure out why. Turns out Keras doesn't automatically know how to rebuild a custom layer like CBAMBlock from a saved .h5 file unless you explicitly register it first. The fix was adding this decorator right above the class definition:

```python
@keras.saving.register_keras_serializable(package="custom")
class CBAMBlock(keras.layers.Layer):
    ...
```

and then passing `custom_objects={"CBAMBlock": CBAMBlock}` whenever loading the model back in. One thing to note is that any model saved before adding this fix has to be retrained, since the old saved file doesn't have the registered name baked into it, so just adding the decorator after the fact doesn't fix already-saved models.

## Why I added CBAM in the first place

A regular CNN without any attention mechanism treats every part of the input image with equal importance, which doesn't really make sense for this problem. When you're looking at an eye image, the actual eye region is what matters, not whatever background or skin is around it. CBAM lets the network learn on its own which channels in the feature maps are most useful, and also which spatial regions of the image deserve more focus, instead of treating everything uniformly. When I compared a version of the lightweight CNN without CBAM against the one with it, the CBAM version gave a noticeably better accuracy, which is part of why I kept it in both architectures.

## References

- Soukupová & Čech (2016) — Real-Time Eye Blink Detection using Facial Landmarks
- Woo et al. (2018) — CBAM: Convolutional Block Attention Module
- Tan & Le (2019) — EfficientNet: Rethinking Model Scaling
- MRL Eye Dataset — http://mrl.cs.vsb.cz/data/eyedataset/
