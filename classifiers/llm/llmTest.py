import numpy as np
from datasets import load_from_disk
import evaluate
from transformers import (
    QuantoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
)

#NOTE just loads and tests the model

dataset = load_from_disk('./llm_data')

#model_path = "answerdotai/ModernBERT-base" #same decoder style model as bert just with 8,000 tokens and not 512
#model_path = './output/ModernBERT-article-classifier/checkpoint-7250'
model_path = './model_dir/ModernBERT-article-classifier'

tokenizer = AutoTokenizer.from_pretrained(model_path)

# Standardized id2label and label2id to use integer keys
id2label = {1: 'retracted', 0: 'non_retracted'}
label2id = {'retracted' : 1, 'non_retracted' : 0}

quantization_config = QuantoConfig(weights="int8") #gives better saving than "int4"

model = AutoModelForSequenceClassification.from_pretrained(
    model_path,
    quantization_config=quantization_config,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    device_map='auto',
    dtype='auto',
    #dtype=torch.float16,
)


def data_preprocesing(row):
    encoding = tokenizer(row['Formated_Text'], truncation=True, padding=True, max_length=2000)
    return encoding

tokenized_data = dataset.map(data_preprocesing, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

auc_metric = evaluate.load("roc_auc")
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")
confusion_metric = evaluate.load("confusion_matrix")

#NOTE it isn't actually clear what this transformation would do and how it would affect the base rates/conditionals.
#The probabilities here are confidence values not frequencies. a 0.01 change in confidence value might not change the expected
#1% of the output results. Would need to analyse the distrobution of confidence values.
def proc_probabilities(probabilities):
    #softmax converts logits to probabilities
    cr = probabilities

    conf_thresh = 0.998
    ls = []
    for x in cr:
        if x >= conf_thresh:
            ls.append(1)
        else:
            ls.append(0)

    return np.array(ls)

    #rho = 0.01 #or some other value less than 1
    #predictions[:, 1] = predictions[:, 1] - rho
    #predictions[:, 2] = predictions[:, 2] + rho
    #return predictions

#TODO save the output logits for data analysis.

#NOTE used to print out a report that describes how well the model performs
def compute_metrics(eval_pred):

    raw_logits, labels = eval_pred

    #print(eval_pred) #NOTE I think I got this whole thing backwards and should've made non_retracted = 0 and retacted = 1
    #data assigns retracted to class 1 and non_retracted to class 0

    #applies soft max
    probabilities = np.exp(raw_logits) / np.exp(raw_logits).sum(-1, keepdims=True)

    #use probabilities of the positive class for ROC AUC
    positive_class_probs = probabilities[:, 1]

    #compute auc
    auc = np.round(auc_metric.compute(prediction_scores=positive_class_probs, references=labels)['roc_auc'], 3)

    #predicts most probable class
    predicted_classes = np.argmax(raw_logits, axis=1)
    #predicted_classes = proc_probabilities(positive_class_probs)

    f1_scores = f1_metric.compute(predictions=predicted_classes, references=labels, average=None)
    precision_scores = precision_metric.compute(predictions=predicted_classes, references=labels, average=None)
    recall_scores = recall_metric.compute(predictions=predicted_classes, references=labels, average=None)

    confusion_matrix = confusion_metric.compute(predictions=predicted_classes, references=labels)
    #0 comes first 1 second
    #non_retracted: 0, retracted: 1
    classes = ['non_retracted', 'retracted']
    #NOTE might be a better way to do this.

    print("Classification Report:")
    for i, name in enumerate(classes):
        print(f"{name}:")
        print(f"  Percision: {precision_scores['precision'][i]:.4f}")
        print(f"  Recall: {recall_scores['recall'][i]:.4f}")
        print(f"  F1 Score: {f1_scores['f1'][i]:.4f}")
        #print(f"{name}: {recall_scores['recall'][i]:.4f}

    f1 = f1_metric.compute(predictions=predicted_classes, references=labels, average="binary")
    precision = precision_metric.compute(predictions=predicted_classes, references=labels, average='binary')
    recall = recall_metric.compute(predictions=predicted_classes, references=labels, average='binary')

    print(f"Precision: {precision['precision']:.4f}")
    print(f"Recall: {recall['recall']:.4f}")
    print(f"F1 Score: {f1['f1']:.4f}")


    accuracy = accuracy_metric.compute(predictions=predicted_classes, references=labels)['accuracy']

    acc = np.round(accuracy, 3)
    print({"Accuracy": acc, "AUC": auc})

    print(confusion_matrix)

    return#NOTE everything printed by compute metrics


trainer = Trainer(model=model)

predictions = trainer.predict(tokenized_data["test"])

#print(predictions)

logits = predictions.predictions
labels = predictions.label_ids

#np.save('logits.npy', logits)
#np.save('labels.npy', labels)

#print("Printed out files")

compute_metrics((logits, labels))

##Saves model
#save_dir = './model_dir/ModernBERT-article-classifier/'
#trainer.save_model(save_dir)
#model.save_pretrained(save_dir)
#tokenizer.save_pretrained(save_dir)
