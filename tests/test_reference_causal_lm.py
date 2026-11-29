"""Independent reference rounds versus real Flower RPC/strategy boundaries on CPU."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fltest.core import HookContext
from fltest.core.config import RunSpec, TestConfig
from fltest.core.orchestrator import expand_run_specs
from fltest.core.wiring import build_hook_runner
from fltest.data.causal_lm import LMCollator, causal_manifest, causal_parameter_digest, causal_parameters, manifest_field
from fltest.frameworks.base import RunResult
from fltest.frameworks.reference.adapter import ReferenceAdapter
from fltest.testing.differential import DifferentialTester, logical_key


def parity_specs(tmp_path, application='finance', **overrides):
    opts=dict(precision='fp32',quantization=None,seq_len=32,local_steps=2,
              gradient_checkpointing=False,lora_r=2,lora_alpha=4,
              checkpoint_dir=str(tmp_path/'checkpoints'),lr_schedule={'min_lr':.0001})
    dataset='hf:flwrlabs/fingpt-sentiment-train'
    distribution='iid'
    if application=='stackoverflow':
        dataset='stackoverflow';distribution='by_user'
        opts.update(method='full',stackoverflow={'train_path':'train.parquet','heldout_path':'heldout.parquet'})
    if application=='medical':
        dataset='hf:flwrlabs/medical-meadow-medical-flashcards'
        opts.update(medical={'pubmedqa_max_samples':2},micro_batch_size=1,grad_accum_steps=2)
    config=dict(task='causal_lm',dataset=dataset,data_distribution=distribution,model_name='hf:tiny/model',
                device='cpu',num_clients=3,dataset_partitions=3,clients_per_round=2,num_rounds=2,
                client_batch_size=2,server_batch_size=2,client_lr=.001,optimizer='SGD',
                client_resources={'num_cpus':1,'num_gpus':0},lm=opts,
                runs=[{'framework':'reference','name':'reference'},{'framework':'flwr','name':'flower'}])
    config.update(overrides)
    return expand_run_specs(TestConfig(**config))


class TinyTokenizer:
    eos_token_id=pad_token_id=2

    def encode(self,text,**kwargs):
        return [{'positive':5,'negative':6,'neutral':7,'yes':8,'no':9,'maybe':10}.get(text,3)]

    def decode(self,tokens,**kwargs):
        words={5:'positive',6:'negative',7:'neutral',8:'yes',9:'no',10:'maybe'}
        return ' '.join(words.get(int(token),'?') for token in tokens if int(token)!=2)

    def apply_chat_template(self,*args,**kwargs):return [1,3,4]

    def save_pretrained(self,path):
        Path(path,'tokenizer_config.json').write_text('{}')


def prepared_data(spec):
    loaders={}
    for cid in range(spec.num_clients):
        rows=[]
        for index in range(4):
            target=5+index%2
            tokens=[1,3+cid,target,2]
            rows.append({'input_ids':tokens,'labels':tokens if spec.dataset=='stackoverflow' else [-100,-100,target,2],
                         'prompt_ids':tokens[:2],'response':'positive' if target==5 else 'negative',
                         'sample_id':cid*10+index,'user_id':str(cid),
                         'finance_row':{'instruction':'Choose','input':f'News {cid} {index}',
                                        'output':'positive' if target==5 else 'negative'}})
        loaders[cid]=DataLoader(rows,batch_size=2,shuffle=True,collate_fn=LMCollator(2))
    evaluation=[]
    for index in range(2):
        tokens=[1,4,5+index,2]
        evaluation.append({'input_ids':tokens,'labels':tokens if spec.dataset=='stackoverflow' else [-100,-100,5+index,2],
                           'prompt_ids':tokens[:2],'response':'positive' if index==0 else 'negative',
                           'sample_id':1000+index,'user_id':f'heldout-{index}'})
    test=DataLoader(evaluation,batch_size=2,collate_fn=LMCollator(2))
    test.pubmedqa_rows=[{'id':str(i),'prompt_ids':[1,4],'gold':'yes' if i==0 else 'no','max_new_tokens':1} for i in range(2)]
    return {'c2loader':loaders,'test_loader':test,'metadata':{'fixture':'tiny-local-v1'}}


def patch_real_models(monkeypatch):
    pytest.importorskip('transformers')
    pytest.importorskip('peft')
    from transformers import GPT2Config,GPT2LMHeadModel
    from peft import LoraConfig,get_peft_model
    from fltest.frameworks.reference import causal_lm as reference_lm

    torch.set_num_threads(1)
    def factory(spec):
        torch.manual_seed(spec.seed)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=32,n_embd=16,n_layer=1,n_head=2,n_positions=64,
                                        resid_pdrop=.1,embd_pdrop=.1,attn_pdrop=.1))
        if spec.lm.method=='lora':
            model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,task_type='CAUSAL_LM',lora_dropout=.1))
        return model
    monkeypatch.setattr('fltest.data.causal_lm.get_causal_model',factory)
    monkeypatch.setattr(reference_lm,'get_causal_model',factory)
    for module in ('fltest.data.causal_lm','fltest.data.medical','fltest.attacks.causal_lm'):
        monkeypatch.setattr(module+'.load_tokenizer',lambda spec:TinyTokenizer())
    return factory


def flower_in_process(spec,data,factory):
    from flwr.common import Code,ndarrays_to_parameters
    from fltest.frameworks.flower.client import FlowerClient
    from fltest.frameworks.flower.server import get_server_app

    model=factory(spec);params=causal_parameters(model,spec);manifest=causal_manifest(model,spec)
    driver=build_hook_runner(spec,load_env_hooks=False)
    history={}
    driver.run('before_simulation',HookContext(cfg=spec,framework='flwr',global_state=params,history=history))
    driver.run('on_data_distribute',HookContext(cfg=spec,framework='flwr',dist_dict=data['c2loader'],
                                               test_data=data['test_loader'],history=history))
    holder={'data_metadata':data['metadata'],manifest_field(spec):manifest,
            'initial_parameters_sha256':causal_parameter_digest(params)}
    app=get_server_app(spec,driver,history,data['test_loader'],holder,initial_params=params)
    strategy=app._server_fn(None).strategy
    parameters=ndarrays_to_parameters(params)
    proxies=[SimpleNamespace(cid=str(cid),get_properties=lambda *args,cid=cid,**kw:
                              SimpleNamespace(status=SimpleNamespace(code=Code.OK),properties={'cid':cid})) for cid in range(spec.num_clients)]
    class Manager:
        def num_available(self):return len(proxies)
        def sample(self,num_clients,min_num_clients):return proxies
    strategy.evaluate(0,parameters)
    for rnd in range(1,spec.num_rounds+1):
        selected=strategy.configure_fit(rnd,parameters,Manager())
        responses=[]
        # Reverse arrival order to exercise canonical client-ID aggregation.
        for proxy,ins in reversed(selected):
            cid=int(proxy.cid)
            client=FlowerClient(data['c2loader'][cid],spec,cid,build_hook_runner(spec)).to_client()
            responses.append((proxy,client.fit(ins)))
        parameters,_=strategy.aggregate_fit(rnd,responses,[])
        strategy.evaluate(rnd,parameters)
    return RunResult(run_id=spec.run_id,run_name=spec.run_name,framework='flwr',history=history,
                     final=dict(history[spec.num_rounds]),extras={
                         'data':data['metadata'],'checkpoint':holder['checkpoint'],
                         manifest_field(spec):manifest,'initial_parameters_sha256':holder['initial_parameters_sha256']})


@pytest.mark.parametrize('application,attacks,defenses',[
    ('finance',[],[]),('stackoverflow',[],[]),('medical',[],[]),
    ('finance',[{'name':'label_flip','target_clients':[1]}],[{'name':'norm_clip'}]),
    ('finance',[{'name':'membership_inference','params':{'target_client':1,'max_samples':2}}],
     [{'name':'gradient_noise','params':{'sigma':.001}}]),
    ('stackoverflow',[{'name':'membership_inference','params':{'unit':'user','max_users':2,'max_samples':2}}],
     [{'name':'secure_aggregation'}]),
    ('finance',[],[{'name':'mpc_aggregation'}]),
])
def test_real_cpu_training_matches_flower_transport_and_hooks(tmp_path,monkeypatch,application,attacks,defenses):
    factory=patch_real_models(monkeypatch)
    specs=parity_specs(tmp_path,application,attacks=attacks,defenses=defenses)
    reference=ReferenceAdapter().run_simulation(specs[0],prepared_data(specs[0]),build_hook_runner(specs[0],load_env_hooks=False))
    flower=flower_in_process(specs[1],prepared_data(specs[1]),factory)
    assert reference.extras['execution']['mode']=='sequential'
    assert reference.extras['initial_parameters_sha256']==flower.extras['initial_parameters_sha256']
    for rnd in range(specs[0].num_rounds+1):
        for key in ('loss','accuracy'):
            assert reference.history[rnd][key]==pytest.approx(flower.history[rnd][key],abs=1e-7)
        for key,value in reference.history[rnd].items():
            if key.startswith('membership_'):
                assert value==pytest.approx(flower.history[rnd][key],abs=1e-7)
        if rnd:
            assert [(c['cid'],c['trained_sample_ids']) for c in reference.history[rnd]['clients']]==[
                (c['cid'],c['trained_sample_ids']) for c in flower.history[rnd]['clients']]
    from safetensors.numpy import load_file
    filename='model.safetensors' if application=='stackoverflow' else 'adapter_model.safetensors'
    first=load_file(Path(reference.extras['checkpoint'])/filename)
    second=load_file(Path(flower.extras['checkpoint'])/filename)
    assert first.keys()==second.keys()
    for key in first:np.testing.assert_allclose(first[key],second[key],atol=1e-7,rtol=1e-6)
    matrix=SimpleNamespace(specs=specs,results=[reference,flower])
    report=DifferentialTester().cross_framework(matrix,metric='loss',tolerance=1e-7)
    assert [o.status for o in report.outcomes]==['PASS'],report.outcomes


def evidence_result(spec):
    return RunResult(run_id=spec.run_id,run_name=spec.run_name,framework=spec.framework,
                     final={'loss':1.,'accuracy':.5},history={
                         0:{'loss':2.,'accuracy':.5},
                         **{rnd:{'loss':1.,'accuracy':.5,'clients':[{'cid':0,'num_samples':1,'trained_sample_ids':[5],
                                             'poisoned_samples':0}]} for rnd in range(1,spec.num_rounds+1)}},
                     extras={'data':{'fingerprint':'source'},'adapter_manifest':'shape',
                             'initial_parameters_sha256':'weights'})


@pytest.mark.parametrize('change,message',[
    ('data','provenance differs'),('initial','initial parameter values differ'),
    ('manifest','manifests differ'),('samples','trained records'),('clients','selected clients'),
    ('missing_round','round-0'),('missing_digest','initialization digest'),('nonfinite','nonfinite'),
    ('missing_metric','missing in some runs'),
    ('intermediate_metric','round 1'),('missing_round_metric','round 1'),
])
def test_lm_oracle_refuses_false_parity_even_when_headline_scores_match(tmp_path,change,message):
    specs=parity_specs(tmp_path);results=[evidence_result(spec) for spec in specs]
    target=results[1]
    if change=='data':target.extras['data']['fingerprint']='different'
    elif change=='initial':target.extras['initial_parameters_sha256']='different'
    elif change=='manifest':target.extras['adapter_manifest']='different'
    elif change=='samples':target.history[1]['clients'][0]['trained_sample_ids']=[6]
    elif change=='clients':target.history[1]['clients'][0]['cid']=1
    elif change=='missing_round':del target.history[0]
    elif change=='missing_digest':del target.extras['initial_parameters_sha256']
    elif change=='nonfinite':target.final['loss']=float('nan')
    elif change=='missing_metric':del target.final['loss']
    elif change=='intermediate_metric':target.history[1]['loss']=2.
    elif change=='missing_round_metric':del target.history[1]['loss']
    report=DifferentialTester().cross_framework(SimpleNamespace(specs=specs,results=results),metric='loss')
    assert report.outcomes[0].status=='FAIL' and message in report.outcomes[0].detail


@pytest.mark.parametrize('field,value', [('clients_per_round',1),('server_batch_size',1),('max_test_data_size',16),
                                         ('tokenizer','other/tokenizer'),('lm.local_steps',3),('lm.precision','fp16')])
def test_lm_logical_key_includes_protocol_and_evaluation_knobs(tmp_path,field,value):
    original=parity_specs(tmp_path)[0];changed=original.model_copy(deep=True)
    if field.startswith('lm.'):setattr(changed.lm,field.split('.')[1],value)
    else:setattr(changed,field,value)
    assert logical_key(original)!=logical_key(changed)
    destination=original.model_copy(deep=True);destination.lm.checkpoint_dir='different/artifacts'
    assert logical_key(original)==logical_key(destination)


def test_reference_lm_resources_do_not_enable_classifier_resource_overrides():
    with pytest.raises(ValueError,match='framework: flwr'):
        RunSpec(run_id='x',run_name='x',framework='reference',client_resources={'num_gpus':1})


def test_lm_oracle_does_not_count_flower_alias_as_another_backend(tmp_path):
    specs=parity_specs(tmp_path)
    specs[0].framework='flower'
    report=DifferentialTester().cross_framework(SimpleNamespace(
        specs=specs,results=[evidence_result(spec) for spec in specs]),metric='loss')
    assert [outcome.status for outcome in report.outcomes]==['SKIP']
    assert 'distinct backends' in report.outcomes[0].detail


def test_reference_lm_honors_before_round_selection(tmp_path,monkeypatch):
    patch_real_models(monkeypatch)
    spec=parity_specs(tmp_path)[0]
    runner=build_hook_runner(spec,load_env_hooks=False)
    def select(ctx):ctx.selected_clients=[2,0]
    runner.register('before_round',select)
    result=ReferenceAdapter().run_simulation(spec,prepared_data(spec),runner)
    for rnd in range(1,spec.num_rounds+1):
        assert [client['cid'] for client in result.history[rnd]['clients']]==[0,2]


def test_reference_lm_rejects_nonfinite_client_update(tmp_path,monkeypatch):
    patch_real_models(monkeypatch)
    spec=parity_specs(tmp_path)[0]
    original=build_hook_runner
    def poisoned_runner(spec):
        runner=original(spec,load_env_hooks=False)
        def poison(ctx):ctx.client_update[0].fill(np.nan)
        runner.register('after_client_train',poison)
        return runner
    monkeypatch.setattr('fltest.frameworks.reference.causal_lm.build_hook_runner',poisoned_runner)
    with pytest.raises(ValueError,match='nonfinite'):
        ReferenceAdapter().run_simulation(spec,prepared_data(spec),original(spec,load_env_hooks=False))


@pytest.mark.parametrize('application',['finance','stackoverflow','medical'])
def test_real_cpu_reference_repeats_include_checkpoint_and_prediction_evidence(tmp_path,monkeypatch,application):
    from fltest.testing.differential import compare_lm_repeats
    patch_real_models(monkeypatch)
    spec=parity_specs(tmp_path,application)[0]
    results=[ReferenceAdapter().run_simulation(spec,prepared_data(spec),
             build_hook_runner(spec,load_env_hooks=False)) for _ in range(2)]
    outcome=compare_lm_repeats(spec,*results,metric='loss',eps=0.)
    assert outcome.status=='PASS',outcome
    assert outcome.evidence['checkpoint']['max_abs_delta']==0.
    assert results[0].extras['checkpoint']!=results[1].extras['checkpoint']


@pytest.mark.parametrize('change,message',[
    ('data','provenance differs'),('initial','initial parameter values differ'),
    ('samples','trained records'),('round_metric','round 1'),('nan_final','nonfinite'),
    ('missing_final','missing'),('predictions','predictions differs'),('missing_predictions','missing predictions'),
    ('weights','checkpoint max'),('nan_weights','nonfinite checkpoint'),('shape','shape or dtype'),
    ('names','tensor names'),('missing_checkpoint','checkpoint evidence'),('same_checkpoint','distinct checkpoint'),
])
def test_repeatability_refuses_matching_headline_with_different_evidence(tmp_path,change,message):
    save_file=pytest.importorskip('safetensors.numpy').save_file
    from fltest.testing.differential import compare_lm_repeats
    spec=parity_specs(tmp_path)[0]
    results=[evidence_result(spec),evidence_result(spec)]
    for index,result in enumerate(results):
        for entry in result.history.values():entry['predictions']=[{'sample_id':10,'response':'yes'}]
        path=tmp_path/str(index);path.mkdir()
        save_file({'weight':np.ones((2,2),dtype='float32')},str(path/'adapter_model.safetensors'))
        result.extras['checkpoint']=str(path)
    target=results[1]
    if change=='data':target.extras['data']['fingerprint']='other'
    elif change=='initial':target.extras['initial_parameters_sha256']='other'
    elif change=='samples':target.history[1]['clients'][0]['trained_sample_ids']=[6]
    elif change=='round_metric':target.history[1]['loss']=2.
    elif change=='nan_final':target.final['loss']=float('nan')
    elif change=='missing_final':del target.final['loss']
    elif change=='predictions':target.history[1]['predictions'][0]['response']='no'
    elif change=='missing_predictions':del target.history[1]['predictions']
    elif change=='missing_checkpoint':del target.extras['checkpoint']
    elif change=='same_checkpoint':target.extras['checkpoint']=results[0].extras['checkpoint']
    else:
        array=np.ones((2,2),dtype='float32');name='weight'
        if change=='weights':array[0,0]=2.
        elif change=='nan_weights':array[0,0]=np.nan
        elif change=='shape':array=np.ones((3,2),dtype='float32')
        elif change=='names':name='different'
        save_file({name:array},str(Path(target.extras['checkpoint'])/'adapter_model.safetensors'))
    outcome=compare_lm_repeats(spec,*results,metric='loss',eps=0.)
    assert outcome.status=='FAIL' and message in outcome.detail,outcome


def test_determinism_command_routes_lm_results_through_strict_evidence_check(tmp_path,monkeypatch):
    from unittest.mock import Mock
    spec=parity_specs(tmp_path)[0]
    results=[evidence_result(spec),evidence_result(spec)]
    results[1].history[1]['loss']=2.
    monkeypatch.setattr('fltest.core.orchestrator.expand_run_specs',lambda config:[spec])
    orchestrator=Mock();orchestrator.run_spec.side_effect=results
    report=DifferentialTester(orchestrator).determinism(TestConfig(),metric='loss',eps=0.)
    assert orchestrator.run_spec.call_count==2
    assert report.outcomes[0].status=='FAIL' and 'round 1' in report.outcomes[0].detail
