"""Synthetic boundary tests are engineering checks, not course metrics."""
import unittest,tempfile,json
from pathlib import Path
import torch
from transformers import GPT2Config
from src.task02_sentiment.models import pool_hidden,last_positions,GPT2Sentiment
from src.task02_sentiment.data import train_sample,tokenizer_for,DynamicCollator

class SentimentBoundaries(unittest.TestCase):
    def test_head_tail_budget_and_short_text(self):
        from src.task02_sentiment.train import encode
        for kind in ['bert','gpt2']:
            tok=tokenizer_for(kind)
            text='Beginning good. '+('middle '*400)+' Ending bad.'
            full=tok(text,add_special_tokens=True)['input_ids']
            encoded=encode([{'text':text,'label':1}],tok,64,'head_tail')[0]
            self.assertEqual(encoded['input_ids'],full[:32]+full[-32:])
            self.assertEqual(sum(encoded['attention_mask']),64)
            short={'text':'not good','label':0}
            self.assertEqual(encode([short],tok,64,'head_tail'),encode([short],tok,64))
    def test_formal_loader_excludes_final_and_prediction(self):
        from src.task02_sentiment.train import load_development
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'corpus.jsonl'
            rows=[{'role':role,'label':label,'clean_hash':role,'source':'train.tsv','text':role}
                  for role,label in [('train',0),('validation',1),('final',1),('prediction',None)]]
            path.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            result=load_development(path)
            self.assertEqual(set(result),{'train','validation'})
            self.assertEqual(sum(map(len,result.values())),2)
    def test_partial_accumulation_matches_full_batch(self):
        torch.manual_seed(11)
        x=torch.randn(7,3);y=torch.randn(7,1)
        full=torch.nn.Linear(3,1);micro=torch.nn.Linear(3,1)
        micro.load_state_dict(full.state_dict())
        torch.nn.functional.mse_loss(full(x),y).backward()
        for start in [0,4]:
            bx=x[start:start+4];by=y[start:start+4]
            (torch.nn.functional.mse_loss(micro(bx),by)*len(bx)).backward()
        for a,b in zip(full.parameters(),micro.parameters()):
            torch.testing.assert_close(a.grad,b.grad/7,atol=1e-6,rtol=1e-6)
    def test_pooling_ignores_padding(self):
        h=torch.tensor([[[1.,2.],[3.,4.],[999.,999.]]]);m=torch.tensor([[1,1,0]])
        torch.testing.assert_close(pool_hidden(h,m,'mean'),torch.tensor([[2.,3.]]))
        torch.testing.assert_close(pool_hidden(h,m,'last'),torch.tensor([[3.,4.]]))
        self.assertEqual(last_positions(m).item(),1)
        with self.assertRaises(ValueError):last_positions(torch.zeros(1,3))
    def test_train_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.jsonl';p.write_text('\n'.join(json.dumps({'role':role,'text':role,'label':label}) for role,label in [('final',1),('prediction',None),('validation',0),('train',1)]))
            self.assertEqual([r['text'] for r in train_sample(p)],['train'])
    def test_tokenizer_and_dynamic_padding(self):
        for kind in ['bert','gpt2']:
            tok=tokenizer_for(kind)
            if kind=='gpt2':self.assertEqual(tok.pad_token_id,tok.eos_token_id)
            b=DynamicCollator(tok,128)([{'text':'Good!','label':1},{'text':'This is a much longer movie review.','label':0}])
            self.assertLess(b['input_ids'].shape[1],128)
            mask=b['attention_mask'];self.assertTrue(torch.all(mask[:,1:]<=mask[:,:-1]))
    def test_gpt2_causal_padding_and_reload(self):
        torch.manual_seed(2026)
        config=GPT2Config(vocab_size=32,n_positions=32,n_embd=16,n_layer=1,n_head=2,num_labels=2,pad_token_id=0,bos_token_id=1,eos_token_id=1,attn_pdrop=0,resid_pdrop=0,embd_pdrop=0)
        model=GPT2Sentiment(config).eval()
        for mode in ['last','mean']:
            model.config.sentiment_pooling=mode
            with torch.inference_mode():
                a=model(input_ids=torch.tensor([[4,5]]),attention_mask=torch.tensor([[1,1]])).logits
                b=model(input_ids=torch.tensor([[4,5,0],[6,7,8]]),attention_mask=torch.tensor([[1,1,0],[1,1,1]])).logits[:1]
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        # Interior EOS is valid when mask=1; pooling uses mask, not token identity.
        self.assertEqual(last_positions(torch.tensor([[1,1,1,0]])).item(),2)
        with torch.inference_mode():
            h1=model.transformer(input_ids=torch.tensor([[4,5,6]]),attention_mask=torch.ones(1,3,dtype=torch.long)).last_hidden_state
            h2=model.transformer(input_ids=torch.tensor([[4,5,9]]),attention_mask=torch.ones(1,3,dtype=torch.long)).last_hidden_state
        torch.testing.assert_close(h1[:,:2],h2[:,:2],atol=1e-6,rtol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored=GPT2Sentiment.from_pretrained(directory).eval()
            with torch.inference_mode():
                actual=restored(input_ids=torch.tensor([[4,5]]),attention_mask=torch.tensor([[1,1]])).logits
            torch.testing.assert_close(a,actual,atol=1e-6,rtol=1e-6)

if __name__=='__main__':unittest.main()
