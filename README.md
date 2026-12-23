# AyurAI

A neural network that predicts your Ayurvedic body type from 25 everyday traits, with a short quiz to try it yourself.

Ayurveda, a traditional Indian system of medicine, describes three body types, or doshas: **Vata**, **Pitta** and **Kapha**. AyurAI learns to tell them apart from traits such as body frame, hair, sleep and mood. The quiz asks about each trait, predicts your main dosha and shows a few matching lifestyle tips.

This is a machine learning project. It is not medical advice.

## Run the quiz

You need Python 3.9 to 3.12.

```bash
git clone https://github.com/surabhirajbhandari/AyuAI.git
cd AyuAI
python3 -m venv .venv
source .venv/bin/activate
pip install tensorflow==2.19.1 streamlit scikit-learn
streamlit run ayurai_app.py
```

The quiz opens in your browser. The first load can take a little while because TensorFlow has to start.

Tested on a Mac with Python 3.9, TensorFlow 2.19.1, Streamlit 1.50 and scikit-learn 1.6. TensorFlow 2.20.0 froze or crashed on the same Mac, so stay on 2.19.1 if you see that.

## How it works

1. **Data:** 5,000 rows, each with 25 traits and one of the three doshas. Every trait has three possible answers.
2. **Encoding:** each answer becomes its own column of 0s and 1s, which gives 75 inputs.
3. **Model:** a Keras network with layers of 128 and 64 units, 30% dropout after each, and an output for each dosha.
4. **Training:** 80% of the rows are used for training and 20% are held out for testing.

## Results

The saved model gets **89.3%** of the 1,000 held-out rows right. Always guessing the most common dosha would get 46.1%.

| Dosha | Predicted correctly |
|---|---|
| Kapha | 446 of 461 (97%) |
| Pitta | 354 of 354 (100%) |
| Vata | 93 of 185 (50%) |

### Limits

- **Vata is the weak spot.** The model mistakes half of the Vata rows for Kapha. Vata is also the smallest group in the data, with 960 of the 5,000 rows.
- **Most of the signal comes from nine traits:** pace of work, voice, body energy, body frame, hunger, hair type, joints, mental activity and body odor. The other 16 have nearly the same mix of doshas for every answer.
- **The score is for this dataset only.** It does not show how well the quiz works for real people.

## Train it again

```bash
pip install seaborn
python AyurAI.py
```

This prints the test accuracy, shows a chart of right and wrong predictions, and replaces `ayurai_model.h5` when you close the chart. Results change slightly each time because training is random.

## Files

| File | What it is |
|---|---|
| `ayurai_app.py` | The Streamlit quiz |
| `AyurAI.py` | Prepares the data, then trains and tests the model |
| `ayurvedic_dosha_dataset.csv` | The dataset |
| `ayurai_model.h5` | The trained model |
| `label_encoder.pkl` | Turns the model's output back into a dosha name |
| `sample_model_input_columns.csv` | The 75 input columns, in the order the model expects |

## Built with

Python, TensorFlow and Keras, scikit-learn, pandas, Streamlit
