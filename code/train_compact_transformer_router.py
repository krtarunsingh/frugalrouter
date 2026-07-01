"""
Optional compact-transformer extension for FrugalRouter.
This script is provided for the next research iteration. It requires internet access
or locally cached Hugging Face model weights. It was not used to produce the main
paper tables in the current release.

Example:
    pip install transformers datasets evaluate accelerate torch scikit-learn pandas
    python train_compact_transformer_router.py --label route --model distilbert-base-uncased
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='data/frugalagentbench_train.csv')
    p.add_argument('--validation', default='data/frugalagentbench_validation.csv')
    p.add_argument('--test', default='data/frugalagentbench_test.csv')
    p.add_argument('--label', default='route')
    p.add_argument('--model', default='distilbert-base-uncased')
    p.add_argument('--outdir', default='compact_transformer_router')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    train = pd.read_csv(args.train)
    val = pd.read_csv(args.validation)
    test = pd.read_csv(args.test)
    le = LabelEncoder()
    train['label'] = le.fit_transform(train[args.label].astype(str))
    val['label'] = le.transform(val[args.label].astype(str))
    test['label'] = le.transform(test[args.label].astype(str))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def tokenize(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=96)

    ds_train = Dataset.from_pandas(train[['text','label']]).map(tokenize, batched=True)
    ds_val = Dataset.from_pandas(val[['text','label']]).map(tokenize, batched=True)
    ds_test = Dataset.from_pandas(test[['text','label']]).map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(le.classes_))

    def compute_metrics(pred):
        labels = pred.label_ids
        preds = np.argmax(pred.predictions, axis=1)
        return {
            'accuracy': accuracy_score(labels, preds),
            'macro_f1': f1_score(labels, preds, average='macro', zero_division=0),
            'weighted_f1': f1_score(labels, preds, average='weighted', zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=args.outdir,
        eval_strategy='epoch',
        save_strategy='epoch',
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        logging_steps=50,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds_train, eval_dataset=ds_val, tokenizer=tokenizer, compute_metrics=compute_metrics)
    trainer.train()
    print(trainer.evaluate(ds_test))
    model.save_pretrained(args.outdir)
    tokenizer.save_pretrained(args.outdir)
    pd.Series(le.classes_).to_csv(f'{args.outdir}/labels.csv', index=False, header=['label'])


if __name__ == '__main__':
    main()
