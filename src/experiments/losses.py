"""KD loss. CE는 정답 토큰 전체, KL은 teacher 상위 k개 토큰으로 다시 정규화한 분포끼리 계산한다."""
import torch
import torch.nn.functional as F

IGNORE = -100


def topk_kl(student_logits, teacher_ids, teacher_logprobs):
    """KL(teacher || student), 위치별 값.

    student_logits: (..., V), teacher_ids / teacher_logprobs: (..., K). 없는 후보의 logprob는 -inf.
    같은 K개 후보 위에서 두 분포를 다시 정규화한다. student는 logit을 바로 정규화해도
    전체 log-prob를 모아 정규화한 것과 같다 (상수 차이는 정규화에서 사라짐).
    """
    missing = torch.isinf(teacher_logprobs)
    s = student_logits.gather(-1, teacher_ids).float().masked_fill(missing, float("-inf")).log_softmax(-1)
    t = teacher_logprobs.float().log_softmax(-1)
    return (t.exp() * (t - s)).masked_fill(missing, 0.0).sum(-1)


def value_token_mask(target, value_ids, n_values):
    """target에서 true/false 값 토큰의 위치만 True. 개수가 n_values와 다르면 오류."""
    mask = [t in value_ids for t in target]
    if sum(mask) != n_values:
        raise ValueError(f"값 토큰이 {sum(mask)}개 (기대 {n_values}개)")
    return mask


def _row_mean(values, mask):
    return (values * mask).sum(-1) / mask.sum(-1).clamp(min=1)


def kd_loss(logits, labels, ce_weight, kl_weight, teacher_ids=None, teacher_logprobs=None, kl_mask=None,
            hard_label_only=None):
    """이미지마다 토큰 평균을 낸 뒤 배치 평균. loss와 가중치를 곱하지 않은 ce, kl을 돌려준다.

    logits: (B, L, V), labels: (B, L), 제외할 위치는 -100. 위치 i의 logit이 위치 i+1의 토큰을 예측한다.
    teacher_ids, teacher_logprobs: (B, L, K), kl_mask: (B, L). labels와 같은 위치를 기준으로 한다.
    hard_label_only: (B,). True인 행은 CE만 가중치 1로 쓴다. kl은 KL을 쓰는 행이 없으면 None.
    """
    logits, labels = logits[:, :-1], labels[:, 1:]
    mask = labels != IGNORE
    ce = F.cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    ce = _row_mean(torch.zeros(mask.shape, device=ce.device, dtype=ce.dtype).masked_scatter(mask, ce), mask)
    if kl_weight == 0:
        return {"loss": ce_weight * ce.mean(), "ce": ce.mean().detach(), "kl": None}

    hard = hard_label_only.to(torch.bool)
    pos = kl_mask[:, 1:].bool() & mask & ~hard[:, None]
    kl = topk_kl(logits[pos], teacher_ids[:, 1:][pos], teacher_logprobs[:, 1:][pos])
    kl = _row_mean(torch.zeros(mask.shape, device=ce.device, dtype=kl.dtype).masked_scatter(pos, kl), pos)
    row = torch.where(hard, ce, ce_weight * ce + kl_weight * kl)
    return {"loss": row.mean(), "ce": ce.mean().detach(), "kl": kl[~hard].mean().detach() if (~hard).any() else None}
