"""Frozen evaluation rule. A missing or malformed prediction is an end-to-end error."""
from sklearn.metrics import classification_report, confusion_matrix


def score(truth, predictions):
    if not truth or not set(predictions).issubset(truth):
        raise ValueError('Unexpected IDs')
    valid = [(y,predictions[k]) for k,y in truth.items() if predictions.get(k) in (0,1)]
    result = dict(planned=len(truth), valid=len(valid), coverage=len(valid)/len(truth),
                  end_to_end_accuracy=sum(y==p for y,p in valid)/len(truth))
    if valid:
        y,p = zip(*valid)
        result['valid_report'] = classification_report(y,p,labels=[0,1],output_dict=True,zero_division=0)
        result['valid_confusion'] = confusion_matrix(y,p,labels=[0,1]).tolist()
    return result
