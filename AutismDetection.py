
from pathlib import Path
from tkinter import messagebox
from tkinter import *
import tkinter
from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn import svm
from sklearn.linear_model import LogisticRegression
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from keras.utils import set_random_seed, to_categorical
from keras.layers import Conv2D, Dense, Flatten, Input, MaxPooling2D
from keras.models import Sequential

main = tkinter.Tk()
main.title("Analysis and Detection of Autism Spectrum Disorder Using Machine Learning Techniques")
main.geometry(f"{min(1300, main.winfo_screenwidth())}x{min(750, main.winfo_screenheight() - 80)}")

DATA_DIR = Path(__file__).resolve().parent / "Dataset"
NUMERIC_FEATURES = {*(f"A{i}_Score" for i in range(1, 11)), "age", "result"}
FEATURE_COLUMNS = (
    *(f"A{i}_Score" for i in range(1, 11)),
    "age", "gender", "ethnicity", "jundice", "austim", "contry_of_res",
    "used_app_before", "result", "age_desc", "relation",
)
TARGET_COLUMN = "Class/ASD"
CLASS_IDS = {"NO": 0, "YES": 1}
SPLIT_SEED = 42

dataset = None
X_train = X_test = y_train = y_test = None
category_codes = {}
classifier = hist = None
model_results = {}


def read_csv(filename, *, training=False):
    frame = pd.read_csv(filename)
    required = [*FEATURE_COLUMNS, TARGET_COLUMN] if training else FEATURE_COLUMNS
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    frame = frame.loc[:, list(required)].copy()
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="raise").fillna(0)
    if not np.isfinite(frame[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float32)).all():
        raise ValueError("Numeric features must be finite.")
    return frame


def clear_results():
    global classifier, hist
    classifier = hist = None
    model_results.clear()


def categories(series):
    return series.astype("string").fillna("").str.strip()


def encode_features(frame, codes):
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    for column, mapping in codes.items():
        features[column] = categories(features[column]).map(mapping).fillna(-1)
    return features.to_numpy(dtype=np.float32)


def upload():
    global dataset, X_train, X_test, y_train, y_test
    filename = filedialog.askopenfilename(initialdir=DATA_DIR)
    if not filename:
        return
    try:
        loaded = read_csv(filename, training=True)
        labels = categories(loaded[TARGET_COLUMN]).str.upper()
        if set(labels) != set(CLASS_IDS):
            raise ValueError("Training labels must include both YES and NO.")
        loaded[TARGET_COLUMN] = labels
    except (OSError, ValueError) as error:
        messagebox.showerror("Upload ASD Dataset", str(error))
        return

    dataset = loaded
    X_train = X_test = y_train = y_test = None
    clear_results()
    pathlabel.config(text=filename)
    text.delete("1.0", END)
    text.insert(END, f"{filename} loaded\n\n{dataset.head()}\n")
    dataset.groupby(TARGET_COLUMN).size().plot(kind="bar")
    plt.title("With & Without Autism Disorder Graph")
    plt.show()


def processDataset():
    global X_train, X_test, y_train, y_test, category_codes
    if dataset is None:
        messagebox.showinfo("Preprocess Data", "Upload a training dataset first.")
        return
    labels = dataset[TARGET_COLUMN].map(CLASS_IDS).to_numpy(dtype=np.int64)
    try:
        train, test, train_labels, test_labels = train_test_split(
            dataset, labels, test_size=0.2, random_state=SPLIT_SEED, stratify=labels
        )
        if len(set(train_labels)) != 2 or len(set(test_labels)) != 2:
            raise ValueError("Both the training and test sets need YES and NO samples.")
    except ValueError as error:
        messagebox.showerror("Preprocess Data", str(error))
        return

    codes = {
        column: {value: code for code, value in enumerate(sorted(categories(train[column]).unique()))}
        for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES
    }
    X_train, X_test = encode_features(train, codes), encode_features(test, codes)
    y_train, y_test = train_labels, test_labels
    category_codes = codes
    clear_results()
    text.delete("1.0", END)
    text.insert(END, f"{dataset.head()}\n\n")
    text.insert(END, f"Total records found in dataset: {len(dataset)}\n")
    text.insert(END, f"Records used to train each model: {len(X_train)}\n")
    text.insert(END, f"Records used to test each model: {len(X_test)}\n\n")


def calculateMetrics(algorithm, predict, testY):
    # Class 0 is No ASD and class 1 is Yes ASD.
    cm = confusion_matrix(testY, predict, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "Precision": precision_score(testY, predict, average="macro", zero_division=0) * 100,
        "Recall": recall_score(testY, predict, average="macro", zero_division=0) * 100,
        "F1 Score": f1_score(testY, predict, average="macro", zero_division=0) * 100,
        "Accuracy": accuracy_score(testY, predict) * 100,
        "Sensitivity": 100 * tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": 100 * tn / (tn + fp) if tn + fp else np.nan,
    }
    model_results[algorithm] = metrics
    for metric in ("Accuracy", "Precision", "Recall", "F1 Score", "Sensitivity", "Specificity"):
        value = metrics[metric]
        display = "N/A" if np.isnan(value) else str(value)
        text.insert(END, f"{algorithm} {metric:<15}: {display}\n")
    text.insert(END, "\n")
    text.update_idletasks()

    class_labels = ["No", "Yes"]
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, xticklabels=class_labels, yticklabels=class_labels,
                annot=True, cmap="viridis", fmt="g")
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()    

def training_ready():
    if X_train is not None:
        return True
    messagebox.showinfo("Train Model", "Upload and preprocess a training dataset first.")
    return False


def run_model(name, model):
    if not training_ready():
        return
    model.fit(X_train, y_train)
    calculateMetrics(name, model.predict(X_test), y_test)


def runSVM():
    run_model("SVM", svm.SVC())


def runKNN():
    run_model("KNN", KNeighborsClassifier(n_neighbors=2))


def runNaiveBayes():
    run_model("Naive Bayes", GaussianNB())


def runlogisticRegression():
    run_model("Logistic Regression", LogisticRegression(solver="liblinear", random_state=SPLIT_SEED))


def runANN():
    run_model("ANN", MLPClassifier(random_state=SPLIT_SEED))


def runCNN():
    global classifier, hist
    if not training_ready():
        return
    set_random_seed(SPLIT_SEED)
    train = X_train[..., np.newaxis, np.newaxis]
    test = X_test[..., np.newaxis, np.newaxis]
    model = Sequential([
        Input(shape=train.shape[1:]),
        Conv2D(32, (1, 1), activation="relu"),
        MaxPooling2D(pool_size=(1, 1)),
        Conv2D(32, (1, 1), activation="relu"),
        MaxPooling2D(pool_size=(1, 1)),
        Flatten(),
        Dense(256, activation="relu"),
        Dense(len(CLASS_IDS), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train, to_categorical(y_train, num_classes=len(CLASS_IDS)),
                        batch_size=16, epochs=30, shuffle=True, verbose=2)
    predicted = np.argmax(model.predict(test, verbose=0), axis=1)
    classifier, hist = model, history
    calculateMetrics("CNN", predicted, y_test)


def detectAutism():
    if classifier is None:
        messagebox.showinfo("Predict", "Train the CNN on the current dataset first.")
        return
    filename = filedialog.askopenfilename(initialdir=DATA_DIR)
    if not filename:
        return
    try:
        frame = read_csv(filename)
    except (OSError, ValueError) as error:
        messagebox.showerror("Predict", str(error))
        return

    features = encode_features(frame, category_codes)
    predicted = np.argmax(classifier.predict(features[..., np.newaxis, np.newaxis], verbose=0), axis=1)
    labels = ["No Autism Disorder Detected", "Autism Disorder Detected"]
    text.delete("1.0", END)
    for row, prediction in zip(features, predicted):
        text.insert(END, f"Test Data = {row} =====> Predicted Output : {labels[prediction]}\n\n")


def graph():
    if not model_results:
        messagebox.showinfo("Performance Graph", "Run a model to see its results.")
        return

    df = pd.DataFrame(
        [(algorithm, metric, value)
         for algorithm, metrics in model_results.items()
         for metric, value in metrics.items()],
        columns=["Parameters", "Algorithms", "Value"],
    )
    df.to_csv("aa.csv",index=False)
    df.pivot(index="Parameters", columns="Algorithms", values="Value").plot(kind='bar')
    plt.show()

def cnngraph():
    if hist is None:
        messagebox.showinfo("CNN Training Graph", "Train the CNN first.")
        return
    accuracy = hist.history['accuracy']
    loss = hist.history['loss']
    plt.figure(figsize=(10,6))
    plt.grid(True)
    plt.xlabel('Iterations/Epoch')
    plt.ylabel('Accuracy')
    plt.plot(accuracy, 'o-', color = 'green')
    plt.plot(loss, 'o-', color = 'orange')
    plt.legend(['CNN Training Accuracy', 'CNN Training Loss'], loc='upper left')
    plt.title('CNN Accuracy & Loss Comparison Graph')
    plt.show()


font = ('times', 14, 'bold')
title = Label(main, text='Analysis and Detection of Autism Spectrum Disorder Using Machine Learning Techniques')
title.config(bg='yellow3', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload ASD Dataset", command=upload)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='brown', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=460,y=100)

processButton = Button(main, text="Preprocess Data", command=processDataset)
processButton.place(x=50,y=150)
processButton.config(font=font1) 

svmButton = Button(main, text="Run SVM Algorithm", command=runSVM)
svmButton.place(x=280,y=150)
svmButton.config(font=font1) 

knnButton = Button(main, text="Run KNN Algorithm", command=runKNN)
knnButton.place(x=530,y=150)
knnButton.config(font=font1) 

nbbutton = Button(main, text="Run NaiveBayes Machine", command=runNaiveBayes)
nbbutton.place(x=730,y=150)
nbbutton.config(font=font1) 

lrButton = Button(main, text="Run Logistic Regression", command=runlogisticRegression)
lrButton.place(x=50,y=200)
lrButton.config(font=font1)

annButton = Button(main, text="Run ANN Algorithm", command=runANN)
annButton.place(x=280,y=200)
annButton.config(font=font1)

cnnButton = Button(main, text="Run CNN Algorithm", command=runCNN)
cnnButton.place(x=530,y=200)
cnnButton.config(font=font1)

detectButton = Button(main, text="Detect Autism from Test Data", command=detectAutism)
detectButton.place(x=730,y=200)
detectButton.config(font=font1)

graphButton = Button(main, text="All Algorithms Performance Graph", command=graph)
graphButton.place(x=50,y=250)
graphButton.config(font=font1)

cnngraphButton = Button(main, text="CNN Training Graph", command=cnngraph)
cnngraphButton.place(x=360,y=250)
cnngraphButton.config(font=font1) 


font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=300)
text.config(font=font1)


main.config(bg='burlywood2')
main.mainloop()
