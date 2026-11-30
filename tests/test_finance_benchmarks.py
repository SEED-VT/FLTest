"""Finance benchmark protocols, provenance, training exclusion and generation scoring."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

from fltest.core.config import TestConfig, load_config
from fltest.core.orchestrator import expand_run_specs
from fltest.data.causal_lm import normalize_text, prepare_finance_data
from fltest.data.finance_benchmarks import (
    SOURCES, benchmark_instruction, benchmark_label, benchmark_prompt,
    evaluate_finance_benchmarks, fiqa_label, official_evaluation_rows,
    prepare_finance_benchmarks, read_benchmark_source, strict_polarity,
)
from fltest.pitfalls import check_learning_gap


def benchmark_spec(**overrides):
    config = dict(task='causal_lm', dataset='hf:flwrlabs/fingpt-sentiment-train',
                  model_name='hf:example/model', device='cpu', num_clients=2, dataset_partitions=2,
                  num_rounds=2, client_batch_size=2, server_batch_size=2,
                  client_resources={'num_cpus': 1, 'num_gpus': 0},
                  lm={'precision':'fp32','quantization':None,'seq_len':256,
                      'finance_benchmarks':{'max_samples_per_benchmark':2}},
                  metrics=['accuracy','loss','fpb_accuracy','fiqa_accuracy','tfns_accuracy','finance_benchmark_accuracy'],
                  runs=[{'framework':'flwr'}])
    config.update(overrides)
    return expand_run_specs(TestConfig(**config))[0]


class CharacterTokenizer:
    eos_token_id = pad_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(c) + 3 for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(int(c)-3) for c in ids if int(c)>2)

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(messages[0]['content'])


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def source_fixtures(tmp_path):
    paths={}
    fpb=tmp_path/'fpb.zip'
    with zipfile.ZipFile(fpb,'w') as archive:
        archive.writestr('FinancialPhraseBank-v1.0/Sentences_50Agree.txt',
                         ''.join(f'News {i} @ mail@{("negative","neutral","positive")[i%3]}\n' for i in range(12)).encode('iso-8859-1'))
        archive.writestr('../unwanted.txt','never extract this')
    paths['fpb']=[fpb]
    paths['fiqa']=[]
    for split in ('train','validation','test'):
        path=tmp_path/(split+'.csv')
        write_csv(path,[{'sentence':f'{split} record {i}','sentiment_score':str((i-2)/10),
                         'format':'post' if i%2 else 'headline'} for i in range(4)])
        paths['fiqa'].append(path)
    tfns=tmp_path/'valid.csv'
    write_csv(tfns,[{'text':f'Tweet {i}','label':str(i%3)} for i in range(6)])
    paths['tfns']=[tfns]
    return paths


def patch_downloads(monkeypatch, paths):
    lookup={(repo,filename):str(path) for name,(repo,files) in SOURCES.items()
            for filename,path in zip(files,paths[name])}
    calls=[]
    def download(repo, filename, **kwargs):
        calls.append((repo,filename,kwargs))
        return lookup[repo,filename]
    monkeypatch.setattr('huggingface_hub.hf_hub_download',download)
    return calls


def test_source_readers_preserve_the_three_distinct_label_conventions(tmp_path):
    paths=source_fixtures(tmp_path)
    fpb=read_benchmark_source('fpb',paths['fpb'])
    fiqa=read_benchmark_source('fiqa',paths['fiqa'])
    tfns=read_benchmark_source('tfns',paths['tfns'])
    assert fpb[0]['input']=='News 0 @ mail' and fpb[0]['target']=='negative'
    assert [row['target'] for row in tfns[:3]]==['negative','positive','neutral']
    assert [row['id'] for row in fiqa[::4]]==['train:0','validation:0','test:0']
    assert 'tweet' in fiqa[1]['instruction'] and 'news' in fiqa[0]['instruction']
    assert not (tmp_path.parent/'unwanted.txt').exists()


@pytest.mark.parametrize('score,expected',[(-.10001,'negative'),(-.1,'neutral'),(.09999,'neutral'),(.1,'positive')])
def test_fiqa_score_boundaries_match_the_reference(score,expected):
    assert fiqa_label(score)==expected


@pytest.mark.parametrize('score',[float('nan'),float('inf')])
def test_fiqa_nonfinite_scores_are_rejected(score):
    with pytest.raises(ValueError,match='finite'):fiqa_label(score)


def test_evaluation_indices_match_numpy_seed42_not_the_training_seed():
    rows=[{'id':str(i)} for i in range(20)]
    expected=np.random.default_rng(42).permutation(20)[:5].tolist()
    assert [int(r['id']) for r in official_evaluation_rows('fpb',rows)]==expected
    assert official_evaluation_rows('fiqa',rows)==official_evaluation_rows('fpb',rows)
    assert official_evaluation_rows('tfns',rows)==rows


def test_preparation_pins_file_hashes_and_excludes_all_eval_groups_even_when_capped(tmp_path,monkeypatch):
    paths=source_fixtures(tmp_path); calls=patch_downloads(monkeypatch,paths)
    spec=benchmark_spec()
    prepared,metadata,groups=prepare_finance_benchmarks(spec,CharacterTokenizer())
    assert {k:len(v) for k,v in prepared.items()}=={'fpb':2,'fiqa':2,'tfns':2}
    assert len(groups['tfns'])==6 and len(groups['fpb'])==3
    assert all(len(call[2]['revision'])==40 for call in calls)
    assert all('trust_remote_code' not in call[2] for call in calls)
    assert metadata['fpb']['source_rows']==12 and metadata['fpb']['full_evaluation_rows']==3
    assert metadata['fpb']['source_files_sha256']['data/FinancialPhraseBank-v1.0.zip']==hashlib.sha256(paths['fpb'][0].read_bytes()).hexdigest()
    assert metadata['tfns']['evaluation_ids']==['validation:0','validation:1']
    assert prepare_finance_benchmarks(spec,CharacterTokenizer())==(prepared,metadata,groups)
    assert benchmark_prompt({'instruction':'Choose','input':'News'})=='Instruction: Choose\nInput: News\nAnswer: '


def test_long_prompts_fail_instead_of_silently_changing_the_benchmark(tmp_path,monkeypatch):
    paths=source_fixtures(tmp_path);patch_downloads(monkeypatch,paths)
    opts=benchmark_spec().lm.model_dump();opts['finance_benchmarks']['max_total_tokens']=16
    with pytest.raises(ValueError,match='not silently truncated'):
        prepare_finance_benchmarks(benchmark_spec(lm=opts),CharacterTokenizer())


def test_benchmark_overlap_is_removed_before_iid_sharding_with_source_ids_preserved(tmp_path,monkeypatch):
    from datasets import Dataset

    paths=source_fixtures(tmp_path);patch_downloads(monkeypatch,paths)
    benchmark_text=next(row['input'] for row in read_benchmark_source('tfns',paths['tfns'])[2:]
                        if int(hashlib.sha256(f"786:{normalize_text(row['input'])}".encode()).hexdigest(),16)/2**256 >= .1)
    rows=[{'instruction':'Choose','input':f'Unique {i}','output':'positive'} for i in range(100)]
    rows.extend([{'instruction':'Choose','input':benchmark_text,'output':'negative'},
                 {'instruction':'Choose','input':'  '+benchmark_text.upper()+'  ','output':'neutral'}])
    raw=Dataset.from_list(rows)
    monkeypatch.setattr('datasets.load_dataset',lambda *a,**kw:raw)
    monkeypatch.setattr('huggingface_hub.HfApi',lambda:SimpleNamespace(
        dataset_info=lambda *a,**kw:SimpleNamespace(sha='training-sha')))
    monkeypatch.setattr('fltest.data.causal_lm.resolve_model_revisions',lambda *a:None)
    monkeypatch.setattr('fltest.data.causal_lm.load_tokenizer',lambda spec:CharacterTokenizer())
    data=prepare_finance_data(benchmark_spec(max_test_data_size=1000))
    used=[r for loader in data['c2loader'].values() for r in loader.dataset]
    assert all(normalize_text(r['finance_row']['input'])!=normalize_text(benchmark_text) for r in used)
    assert data['metadata']['excluded_benchmark_train_row_ids']==[100,101]
    assert not {100,101} & {r['sample_id'] for r in used}
    assert data['metadata']['train_rows']+data['metadata']['holdout_rows']+2==len(raw)
    assert hasattr(data['test_loader'],'finance_benchmarks')
    options=benchmark_spec().lm.model_dump();options['finance_benchmarks']=None
    legacy=prepare_finance_data(benchmark_spec(lm=options,metrics=['accuracy','loss'],max_test_data_size=1000))
    assert [r['sample_id'] for r in data['test_loader'].dataset]==[r['sample_id'] for r in legacy['test_loader'].dataset]


@pytest.mark.parametrize('response,expected,strict',[
    ('positive','positive','positive'),('Negative.','negative','negative'),
    ('negative but positive','positive',None),('POSITIVE','neutral','positive'),
    ('unrecognized text','neutral',None),('The sentiment is mildly negative.','negative','negative'),
])
def test_reference_scoring_quirks_are_retained_and_diagnosed(response,expected,strict):
    assert benchmark_label(response)==expected
    assert strict_polarity(response)==strict


def test_generation_scores_each_dataset_separately_and_averages_datasets_equally():
    tokenizer=CharacterTokenizer()
    replies=iter(['nonsense','positive','negative','The sentiment is negative.'])
    class Model:
        def eval(self):pass
        def generate(self,input_ids,**kwargs):
            assert kwargs['do_sample'] is False and kwargs['use_cache'] is True
            return torch.cat([input_ids,torch.tensor([tokenizer.encode(next(replies))])],dim=1)
    def row(sid,target):return {'id':sid,'target':target,'prompt_ids':tokenizer.encode('Instruction: x\nInput: x\nAnswer: '),'max_new_tokens':32}
    data={'fpb':[row('f1','neutral'),row('f2','positive')],
          'fiqa':[row('q1','positive')],'tfns':[row('t1','negative')]}
    metrics,predictions=evaluate_finance_benchmarks(Model(),tokenizer,data,benchmark_spec())
    assert metrics['fpb_accuracy']==1 and metrics['fpb_strict_accuracy']==.5
    assert metrics['fpb_label_parse_rate']==.5 and metrics['fpb_evaluation_samples']==2
    assert metrics['fiqa_accuracy']==0 and metrics['tfns_accuracy']==1
    assert metrics['finance_benchmark_accuracy']==pytest.approx(2/3)
    assert predictions['fpb'][0]['response']=='nonsense'


@pytest.mark.parametrize('changes,message',[
    ({'max_samples_per_benchmark':0},'greater than 0'),
    ({'max_new_tokens':512},'leave room'),({'max_total_tokens':0},'greater than or equal'),
    ({'fpb_revision':' '},'nonempty'),
])
def test_benchmark_configuration_guards(changes,message):
    opts=benchmark_spec().lm.model_dump();opts['finance_benchmarks'].update(changes)
    with pytest.raises(ValueError,match=message):benchmark_spec(lm=opts)


def test_finance_benchmark_settings_are_opt_in_and_change_run_ids():
    root=Path(__file__).resolve().parents[1]
    legacy=expand_run_specs(load_config(root/'examples/configs/finance_learning_check.yaml'))[0]
    assert legacy.run_id=='48abed612c' and 'finance_benchmarks' not in legacy.lm.run_settings()
    opts=benchmark_spec().lm.model_dump();opts['finance_benchmarks']['max_samples_per_benchmark']=3
    assert benchmark_spec().run_id!=benchmark_spec(lm=opts).run_id
    opts['finance_benchmarks']=None
    with pytest.raises(ValueError,match='Unsupported causal_lm metrics'):benchmark_spec(lm=opts)
    with pytest.raises(ValueError,match='requires the Finance dataset'):
        benchmark_spec(dataset='hf:flwrlabs/medical-meadow-medical-flashcards')


def test_learning_gap_can_use_the_benchmark_mean_and_checks_metric_availability():
    opts=benchmark_spec().lm.model_dump();opts['learning_gap']={'metric':'finance_benchmark_accuracy'}
    spec=benchmark_spec(lm=opts)
    result={'status':'success','params':spec.summary(),'history':{'0':{'finance_benchmark_accuracy':.5}},
            'final':{'finance_benchmark_accuracy':.51}}
    assert check_learning_gap(result)[0].evidence['improvement']==pytest.approx(.01)
    result['final']['finance_benchmark_accuracy']=.6
    assert not check_learning_gap(result)
    opts['finance_benchmarks']=None
    with pytest.raises(ValueError,match='require lm.finance_benchmarks'):benchmark_spec(lm=opts,metrics=['accuracy','loss'])


def test_triggered_finance_asr_does_not_require_or_rescore_benchmarks(monkeypatch):
    from fltest.data.causal_lm import LMCollator, evaluate_causal_model

    tokenizer=CharacterTokenizer()
    monkeypatch.setattr('fltest.data.causal_lm.load_tokenizer',lambda spec:tokenizer)
    def forbidden(*args,**kwargs):raise AssertionError('ASR must not score clean benchmarks')
    monkeypatch.setattr('fltest.data.finance_benchmarks.evaluate_finance_benchmarks',forbidden)
    class Model:
        def eval(self):pass
        def __call__(self,**kwargs):return SimpleNamespace(loss=torch.tensor(1.))
        def generate(self,input_ids,**kwargs):
            return torch.cat([input_ids,torch.tensor([tokenizer.encode('positive')])],dim=1)
    batch=LMCollator(2)([{'input_ids':[3,4,2],'labels':[-100,4,2],
                         'prompt_ids':[3],'response':'positive','sample_id':0}])
    loss,accuracy=evaluate_causal_model(Model(),[batch],benchmark_spec())
    assert loss==1 and accuracy==1
