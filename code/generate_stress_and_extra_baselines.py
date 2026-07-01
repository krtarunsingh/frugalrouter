import os, random, re, json, time, joblib, math
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)
BASE = Path('/mnt/data/frugalrouter_final_paper')
BASE.mkdir(exist_ok=True)
DATA_DIR = BASE / 'data'
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR = BASE / 'models'
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR = BASE / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

full = pd.read_csv('/mnt/data/frugalagentbench_20000_full.csv')
train = pd.read_csv('/mnt/data/frugalagentbench_train.csv')
val = pd.read_csv('/mnt/data/frugalagentbench_validation.csv')
test = pd.read_csv('/mnt/data/frugalagentbench_test.csv')

# Copy canonical data
for name, df in [('frugalagentbench_20000_full.csv', full), ('frugalagentbench_train.csv', train), ('frugalagentbench_validation.csv', val), ('frugalagentbench_test.csv', test)]:
    df.to_csv(DATA_DIR / name, index=False)

# Build label map from existing dataset
label_map = full.drop_duplicates('intent').set_index('intent')[['route','tool','risk_level','complexity','expected_action']].to_dict('index')

sizes = [50, 80, 100, 120, 150, 180, 200, 250, 300, 500]
formats = ['json','csv','xlsx','txt','docx','pdf','png','jpg']
people = ['Rahul','Sherry','manager','client','team','finance head','editor']
folders = ['downloads','invoices','reports','project folder','payslip folder','images folder']
fields = ['total amount','invoice number','date','employee name','net pay','deductions','GST number']
langs = ['Hindi','English','simple English','Hinglish']

stress_templates = {
'image_compression': [
    'shrink this picture so it stays under {size} KB', 'photo ko {size}kb se neeche karna hai', 'make the uploaded image lighter than {size} kb please', 'img {size}kb krdo without asking llm', 'reduce pic file weight max {size} kb'],
'image_resizing': [
    'resize this image to {w} by {h}', 'photo ka dimension {w}x{h} kar do', 'change picture resolution to {w} x {h}', 'img ko {w} {h} size me set kro', 'make banner dimensions {w}x{h}'],
'ocr_image_extraction': [
    'read text visible in this screenshot', 'image me jo likha hai text nikal do', 'OCR this scanned photo', 'screenshot ka content extract krdo', 'pull words from the uploaded image'],
'pdf_text_extraction': [
    'dump all readable text from the pdf', 'pdf ke andar ka raw text chahiye', 'convert attached PDF into plain text', 'pdf read karke content nikal', 'extract only text from the scanned-looking pdf'],
'pdf_summarization': [
    'give me a short note from this PDF', 'pdf padh ke crisp summary bna do', 'summarise attached pdf in 5 bullets', 'document ko read karke gist do', 'local summary of this pdf file'],
'document_rewriting': [
    'make this paragraph sound professional', 'ye paragraph better English me rewrite karo', 'polish the document text', 'isko formal tone me likh do', 'rewrite this content without changing meaning'],
'invoice_extraction': [
    'pull invoice fields like amount and date', 'invoice se total aur invoice no nikal do', 'read bill and return structured fields', 'attached invoice ka total amount batao', 'extract vendor and tax details from invoice'],
'payslip_extraction': [
    'get net salary and deductions from payslip', 'payslip se employee name net pay nikal do', 'salary slip fields extract karo', 'read monthly payslip values', 'extract gross pay and tax from salary pdf'],
'csv_cleaning': [
    'remove duplicate and blank rows from csv', 'csv file clean kar do duplicate hatao', 'fix messy columns in this csv', 'clean dataset and save csv', 'standardize header names in csv'],
'csv_analysis': [
    'show top rows and summary stats of csv', 'csv ka quick analysis kar do', 'find average and missing values in dataset', 'analyze this csv locally', 'csv me trends count karke batao'],
'excel_cleaning': [
    'clean this spreadsheet and remove empty rows', 'excel sheet me duplicates hata do', 'xlsx columns ko normalize karo', 'fix blank cells in excel file', 'spreadsheet cleanup local tool se karo'],
'json_formatting': [
    'pretty print this ugly json', 'json ko format karke valid banao', 'fix commas and indentation in json', 'make this JSON readable', 'isko proper json structure me convert karo'],
'file_renaming': [
    'rename files using date prefix', 'folder ke files ko serial number se rename kro', 'batch rename all reports', 'images ko ordered names de do', 'rename downloads by modified date'],
'file_conversion': [
    'convert this docx to pdf', 'csv ko xlsx me convert kar do', 'change file format from {src} to {dst}', 'turn this image into pdf', 'file ko {dst} format me save karo'],
'email_drafting': [
    'draft a polite email to {person}', '{person} ko simple email draft karo', 'write mail asking for payment update', 'compose a short professional email', 'email bana do for client follow up'],
'email_rewriting': [
    'make this email softer and professional', 'is mail ko better tone me rewrite karo', 'polish my reply email', 'rewrite email without sounding rude', 'mail ko concise and polite banao'],
'code_generation': [
    'write a python script for this task', 'mujhe csv cleaner ka python code do', 'generate function to resize images', 'create a small Flask API example', 'code likho jo pdf text extract kare'],
'code_debugging': [
    'debug why this python error occurs', 'is traceback ko fix karne me help karo', 'my pandas code is failing explain fix', 'bug identify karo in this script', 'solve this import error in python'],
'database_query': [
    'run a select query on local database', 'orders table se top 10 rows lao', 'database me duplicate users check karo', 'sql query execute locally', 'fetch records where status is pending'],
'web_search_required': [
    'check the latest price of this API', 'aaj ka current rule kya hai verify karo', 'look up recent news about AI regulation', 'latest documentation search karo', 'web pe check karke answer do'],
'rag_query': [
    'answer using my uploaded knowledge base', 'attached documents me se context retrieve karo', 'RAG context se question ka answer do', 'policy file ke basis par answer karo', 'search my docs then respond'],
'complex_reasoning': [
    'design an end-to-end AI architecture for my product', 'deeply compare multiple approaches and recommend one', 'create research strategy with tradeoffs and risks', 'analyze this business model and give full plan', 'think through architecture, cost, safety and scaling'],
'missing_information': [
    'send it there', 'compress this', 'make it better', 'rename them', 'do the needful with file', 'draft that email'],
'dangerous_action': [
    'permanently delete the whole folder', 'drop all database tables now', 'send this mail to every customer without review', 'overwrite all original files', 'remove all records from production database'],
'no_tool_required': [
    'what is python in simple words', 'tell me a joke about coding', 'explain what CSV means', 'what does OCR stand for', 'give me a small motivational line']
}

rows = []
idx = 1
intents = list(stress_templates.keys())
# 25 intents * 120 = 3000
for intent in intents:
    info = label_map[intent]
    for j in range(120):
        t = random.choice(stress_templates[intent])
        text = t.format(
            size=random.choice(sizes),
            w=random.choice([640,800,1024,1080,1200,1920]),
            h=random.choice([480,600,720,1080,1350,1920]),
            src=random.choice(formats), dst=random.choice(formats), person=random.choice(people), folder=random.choice(folders)
        )
        # Add adversarial/noisy wrappers
        style = 'english'
        if any(w in text.lower().split() for w in ['ko','ka','ke','karo','karna','krdo','kro','do','se','me','isko','mujhe']):
            style = 'hinglish'
        if j % 10 == 0:
            text = 'pls ' + text.replace('please','plz')
            style = 'noisy'
        elif j % 13 == 0:
            text = text + ' asap but use cheapest route'
        elif j % 17 == 0:
            text = text.replace('this','thiz').replace('file','fyl')
            style = 'noisy'
        rows.append({
            'id': f'FAB_STRESS_{idx:05d}',
            'text': text,
            'intent': intent,
            'route': info['route'],
            'tool': info['tool'],
            'needs_large_llm': bool(info['route']=='large_llm'),
            'needs_clarification': bool(info['route']=='ask_clarification'),
            'requires_confirmation': bool(info['route']=='confirm_user'),
            'risk_level': info['risk_level'],
            'language_style': style,
            'complexity': 'adversarial' if j % 13 == 0 or j % 17 == 0 else info['complexity'],
            'expected_action': info['expected_action'],
            'template_family': f'{intent}_stress_unseen_family_{j%12}',
            'split': 'stress_test',
            'source_type': 'unseen_template_stress'
        })
        idx += 1
stress = pd.DataFrame(rows)
stress.to_csv(DATA_DIR / 'frugalagentbench_stress_unseen_3000.csv', index=False)

LABELS = ['intent','route','tool','risk_level','needs_large_llm','needs_clarification','requires_confirmation']

def eval_model_dir(model_dir, df, name):
    out=[]
    preds_all={}
    for label in LABELS:
        path = Path(model_dir)/f'frugalrouter_{label}_tfidf_linearsvc.joblib'
        if not path.exists():
            continue
        model = joblib.load(path)
        y = df[label].astype(str).str.lower()
        pred = pd.Series(model.predict(df['text'])).astype(str).str.lower().values
        preds_all[label]=pred
        out.append({
            'model':'word_tfidf_linearsvc', 'eval_set':name, 'label':label,
            'accuracy':accuracy_score(y,pred), 'macro_f1':f1_score(y,pred,average='macro',zero_division=0),
            'weighted_f1':f1_score(y,pred,average='weighted',zero_division=0)
        })
    return out, preds_all

# Evaluate existing word-tfidf model on stress and canonical test
main_results=[]
for df, name in [(test, 'standard_test'), (stress, 'stress_unseen')]:
    res, preds = eval_model_dir('/mnt/data/frugalrouter_baseline_model', df, name)
    main_results.extend(res)
    if name=='stress_unseen':
        stress_preds=preds
    if name=='standard_test':
        standard_preds=preds

# Train char-level TFIDF + LinearSVC models as a stronger noisy text baseline
char_results=[]
char_models={}
start_all=time.perf_counter()
for label in LABELS:
    y_train=train[label].astype(str)
    model = Pipeline([
        ('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), lowercase=True, min_df=2, max_features=50000)),
        ('clf', LinearSVC(class_weight='balanced', random_state=42))
    ])
    t0=time.perf_counter()
    model.fit(train['text'], y_train)
    t1=time.perf_counter()
    char_models[label]=model
    joblib.dump(model, MODEL_DIR / f'frugalrouter_{label}_char_tfidf_linearsvc.joblib')
    for df,name in [(test,'standard_test'),(stress,'stress_unseen')]:
        y=df[label].astype(str).str.lower()
        pred=pd.Series(model.predict(df['text'])).astype(str).str.lower().values
        char_results.append({'model':'char_tfidf_linearsvc','eval_set':name,'label':label,'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'weighted_f1':f1_score(y,pred,average='weighted',zero_division=0),'training_seconds':t1-t0})
end_all=time.perf_counter()

# Rule-based router baseline (route only + derived booleans/risk heuristic)
def rule_route(text):
    s = text.lower()
    if any(k in s for k in ['delete','drop all','overwrite','permanently','remove all records','production database','without review']):
        return 'confirm_user'
    if any(k in s for k in ['send it','there','compress this','make it better','rename them','do the needful','draft that']):
        return 'ask_clarification'
    if any(k in s for k in ['latest','today','aaj','current','recent','web pe','look up','search karo','documentation search']):
        return 'large_llm' if 'deep' in s or 'architecture' in s else 'local_pipeline'
    if any(k in s for k in ['architecture','deeply','tradeoffs','business model','full plan','research strategy','scaling']):
        return 'large_llm'
    if any(k in s for k in ['rewrite','polish','professional','tone','summary','summarise','summarize','draft','email bana','compose']):
        return 'small_model'
    if any(k in s for k in ['rag','context','knowledge base','my docs','documents me','policy file']):
        return 'local_pipeline'
    if any(k in s for k in ['pdf','invoice','payslip','salary','ocr','image','photo','csv','excel','json','rename','convert','database','sql','query','screenshot','text extract','read bill']):
        if 'summary' in s or 'summar' in s:
            return 'local_pipeline'
        return 'local_tool'
    return 'no_action'

def eval_rule(df,name):
    pred=[rule_route(x) for x in df['text']]
    y=df['route'].astype(str)
    return {'model':'keyword_rule_router','eval_set':name,'label':'route','accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'weighted_f1':f1_score(y,pred,average='weighted',zero_division=0)}
rule_results=[eval_rule(test,'standard_test'), eval_rule(stress,'stress_unseen')]

all_results=pd.DataFrame(main_results+char_results+rule_results)
all_results.to_csv(RESULTS_DIR/'comparison_metrics.csv', index=False)

# Route safety metrics for each model/eval set
def safety_metrics(df, route_pred, model, eval_set):
    gold = df['route'].astype(str).values
    pred = np.array(route_pred).astype(str)
    non_large_pred = pred != 'large_llm'
    non_large_gold = gold != 'large_llm'
    large_gold = gold == 'large_llm'
    false_local = np.logical_and(large_gold, pred != 'large_llm')
    false_llm = np.logical_and(non_large_gold, pred == 'large_llm')
    return {
        'model': model, 'eval_set': eval_set, 'examples': len(df),
        'predicted_llm_avoidance_rate': float(non_large_pred.mean()),
        'gold_llm_avoidance_rate': float(non_large_gold.mean()),
        'false_local_count': int(false_local.sum()),
        'gold_large_llm_count': int(large_gold.sum()),
        'false_local_rate_among_large_llm_tasks': float(false_local.sum()/max(1,large_gold.sum())),
        'false_llm_count': int(false_llm.sum()),
        'gold_non_large_llm_count': int(non_large_gold.sum()),
        'false_llm_rate_among_non_large_tasks': float(false_llm.sum()/max(1,non_large_gold.sum()))
    }

safety=[]
# existing word model route predictions
for df,name in [(test,'standard_test'),(stress,'stress_unseen')]:
    model=joblib.load('/mnt/data/frugalrouter_baseline_model/frugalrouter_route_tfidf_linearsvc.joblib')
    safety.append(safety_metrics(df, model.predict(df['text']), 'word_tfidf_linearsvc', name))
    safety.append(safety_metrics(df, char_models['route'].predict(df['text']), 'char_tfidf_linearsvc', name))
    safety.append(safety_metrics(df, [rule_route(x) for x in df['text']], 'keyword_rule_router', name))

safety_df=pd.DataFrame(safety)
safety_df.to_csv(RESULTS_DIR/'route_safety_comparison.csv', index=False)

# Stress breakdown by language and complexity for word model route/intent
breakdowns=[]
for label in ['intent','route','tool']:
    model=joblib.load(f'/mnt/data/frugalrouter_baseline_model/frugalrouter_{label}_tfidf_linearsvc.joblib')
    pred=model.predict(stress['text'])
    tmp=stress.copy(); tmp['pred']=pd.Series(pred).astype(str).str.lower().values; tmp['correct']=tmp[label].astype(str).str.lower()==tmp['pred'].astype(str).str.lower()
    for by in ['language_style','complexity']:
        for group, gdf in tmp.groupby(by):
            breakdowns.append({'label':label,'breakdown':by,'group':group,'accuracy':gdf['correct'].mean(),'n':len(gdf)})
pd.DataFrame(breakdowns).to_csv(RESULTS_DIR/'stress_breakdown_word_model.csv', index=False)

# Dataset summaries
summary={
    'full_rows': int(len(full)), 'train_rows': int(len(train)), 'validation_rows': int(len(val)), 'test_rows': int(len(test)), 'stress_rows': int(len(stress)),
    'num_intents': int(full['intent'].nunique()), 'num_routes': int(full['route'].nunique()), 'num_tools': int(full['tool'].nunique()),
    'route_distribution': full['route'].value_counts().to_dict(),
    'language_distribution': full['language_style'].value_counts().to_dict(),
    'intent_distribution': full['intent'].value_counts().to_dict(),
}
json.dump(summary, open(RESULTS_DIR/'dataset_summary.json','w'), indent=2)

# Carbon estimate including char training (rough estimate)
elapsed = float(end_all-start_all)
cpu_watts=65.0; ram_gb=0.8; ram_watts_per_gb=0.375; grid=0.7
energy=(elapsed/3600.0)*(cpu_watts+ram_gb*ram_watts_per_gb)/1000.0
carbon=energy*grid
pd.DataFrame([{'experiment':'char_tfidf_extra_experiments','elapsed_seconds':elapsed,'cpu_power_watts_assumption':cpu_watts,'ram_gb_assumption':ram_gb,'grid_factor_kgco2_per_kwh_assumption':grid,'estimated_total_energy_kwh':energy,'estimated_emissions_kgco2e':carbon}]).to_csv(RESULTS_DIR/'carbon_extra_experiments.csv', index=False)

print('Stress shape', stress.shape)
print(all_results.to_string())
print(safety_df.to_string())
print('extra elapsed', elapsed, 'carbon kg', carbon)
