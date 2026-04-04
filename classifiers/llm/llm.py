import numpy as np
import torch
from datasets import DatasetDict, Dataset, load_from_disk
from peft import LoraConfig, get_peft_model, TaskType, PeftModel, PeftConfig
import evaluate
from transformers import (
    QuantoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorWithPadding,
    Trainer,
)

dataset = load_from_disk('./llm_data')

#NOTE works on this machine but you just can't run bnb quantization as it requires quantization.

#NOTE try the GGUF after you try the unsloth to compare
#model_path = "DevQuasar/Llama-3.2-3B-GGUF"
#model_path = "unsloth/Llama-3.2-3B-bnb-4bit"
#model_path = "google-bert/bert-base-uncased"
model_path = "answerdotai/ModernBERT-base" #same decoder style model as bert just with 8,000 tokens and not 512

#model_path = './output/ModernBERT-article-classifier/checkpoint-7250'
#model_path = './output/FineTuned-ModernBERT-article-classifier/checkpoint-3625'

tokenizer = AutoTokenizer.from_pretrained(model_path)

# Standardized id2label and label2id to use integer keys
id2label = {0: 'retracted', 1: 'non_retracted'}
label2id = {'retracted' : 0, 'non_retracted' : 1}

quantization_config = QuantoConfig(weights="int8") #gives better saving than "int4"

#NOTE bits and bytes doesn't work on apple silicoln
# quantization_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4", # normalized float 4
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_use_double_quant=True,
# )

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

##For bert-base-uncased
## Freezing base model parameters except for the pooler layer
#for name, param in model.base_model.named_parameters():
#    param.requires_grad = False
#
#for name, param in model.base_model.named_parameters():
#    if "pooler" in name:
#        param.requires_grad = True
##NOTE this should break everything

##For ModernBERT-base
#for name, param in model.base_model.named_parameters():
#    if "layers.21" in name:
#        param.requires_grad = True
#    elif "layers.20" in name:
#        param.requires_grad = True
#    elif "layers.19" in name:
#        param.requires_grad = True
#    elif "layers.18" in name:
#        param.requires_grad = True
#    elif "layers.17" in name:
#        param.requires_grad = True
#    elif "layers.16" in name:
#        param.requires_grad = True
#    elif "final_norm.weight" == name:
#        param.requires_grad = True
#    else:
#        param.requires_grad = False

def data_preprocesing(row):
    #encoding = tokenizer(row['Formated_Text'], truncation=True, max_length=512)#TODO keep until it starts working
    encoding = tokenizer(row['Formated_Text'], truncation=True, padding=True, max_length=2000)
    # Assuming the original dataset has a 'label' column with boolean values (False for retracted, True for non_retracted)
    # Convert boolean label to integer (0 or 1)
    #encoding['is_retracted'] = int(row['is_retracted'])
    return encoding

tokenized_data = dataset.map(data_preprocesing, batched=True)
#tokenized_data.set_format("torch")# NOTE set when you set up the pytorch optimizations

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy = evaluate.load("accuracy")
auc_score = evaluate.load("roc_auc")

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    #applies soft max
    probabilities = np.exp(predictions) / np.exp(predictions).sum(-1, keepdims=True)

    #use probabilities of the positive class for ROC AUC
    positive_class_probs = probabilities[:, 1]

    #compute auc
    auc = np.round(auc_score.compute(prediction_scores=positive_class_probs, references=labels)['roc_auc'], 3)

    #predicts most probable class
    predicted_classes = np.argmax(predictions, axis=1)
    #compute accuracy
    acc = np.round(accuracy.compute(predictions=predicted_classes, references=labels)['accuracy'], 3)

    return {"Accuracy": acc, "AUC": auc}

#NOTE bumping up the rank seems to be a great way to boost the complexity without affecting performance too much

#adapter_model_name = "./model_dir/ModernBERT-article-classifier/"
#
##config = PeftConfig.from_pretrained(adapter_model_name)
#
## The PeftModel will automatically find and load the adapter_model.safetensors file
#model = PeftModel.from_pretrained(model, adapter_model_name)
#model = model.merge_and_unload() #merges lora weights with modal and removes the training adapter.
#NOTE this is by the book exactly how you should do it I think the error was caused by the new lora config initializing itself with non-zero weights

lora_config = LoraConfig(
    #r = 32,
    #r = 8,
    r = 16,#NOTE you are using this the exact oppisite way you should you have a problem with overfitting and you're increasing complexity.
    task_type=TaskType.SEQ_CLS,
    #target_modules=["*"],
    #target_modules=["query", "value"],
    target_modules = ['Wqkv', 'Wo', 'Wi'],#for ModernBert
    #layers_to_transform = [16, 17, 18, 19, 20, 21],#NOTE perfectly replicates the previous for loop
                                                   #that would freeze the model params
    #layers_to_transform = list(range(10,21)),#NOTE affects memory usage more than complexity
    #layers_pattern = 'layers',

    #modules_to_save=["lm_head"],
    inference_mode=False,
    lora_alpha = 16 * 2,
    #lora_dropout = 0.1,#NOTE setting this doubles the time for each iteration
    lora_dropout = 0,#TODO add bias=None
)
#may want to try it with weight decay

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
#model.add_adapter(lora_config, adapter_name="lora_1")

#model.train()
#model.gradient_checkpointing_enable()
#model = prepare_model_for_kbit_training(model) #I think needs a different peft method than Lora

training_args = TrainingArguments(
    output_dir = './output/ModernBert-article-classifier',
    learning_rate = 1e-4, #NOTE it overfit during training should probably reduce.
    per_device_train_batch_size = 4,
    per_device_eval_batch_size = 4,
    num_train_epochs = 10,
    logging_steps=1,
    weight_decay = 1e-4,
    eval_strategy = 'epoch',
    save_strategy = 'epoch',
    load_best_model_at_end = True,
    #report_to="none"
)

trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data['train'],
        #eval_dataset=tokenized_data['test'],
        eval_dataset=tokenized_data['val'], #test is for external validation
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        )

#predictions = trainer.predict(tokenized_data["test"])
#
#logits = predictions.predictions
#labels = predictions.label_ids
#
#metrics = compute_metrics((logits, labels))
#print(metrics)

#model_path = './output/ModernBERT-article-classifier/checkpoint-7250'

trainer.train()

#trainer.train(resume_from_checkpoint='./output/ModernBERT-article-classifier/checkpoint-10875')

predictions = trainer.predict(tokenized_data["test"])

logits = predictions.predictions
labels = predictions.label_ids

metrics = compute_metrics((logits, labels))
print(metrics)

save_dir = './model_dir/ModernBERT-article-classifier/'
trainer.save_model(save_dir)
