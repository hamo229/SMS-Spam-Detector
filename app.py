from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow import keras

app = Flask(__name__)

model = keras.models.load_model("spam_model.keras")

@app.route('/', methods=['GET', 'POST'])
def index():
    message = ''
    label = ''
    prob = 0.0
    reply = ''

    if request.method == 'POST':
        message = request.form.get('message', '')
        if message:
            inp = tf.constant([message])
            preds = model.predict(inp)
            prob = float(preds[0][0])
            label = 'Spam' if prob > 0.5 else 'Ham'
            reply = generate_reply(label, message)

    return render_template('index.html', message=message, label=label, prob=prob, reply=reply)


def generate_reply(label, message):

    if label == 'Spam':
        return "⚠️ This looks like spam. Don't click any links!"
    else:
        return "Looks safe. You can reply normally."

if __name__ == '__main__':
    app.run(debug=True)