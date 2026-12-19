"""losses.py CPU 단위 테스트:  CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover tests -v"""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "experiments"))
from losses import IGNORE, kd_loss, topk_kl, value_token_mask

B, L, V, K = 3, 9, 50, 20


class LossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(B, L, V, dtype=torch.float64)
        self.labels = torch.randint(0, V, (B, L))
        self.labels[:, :3] = IGNORE       # 프롬프트
        self.labels[0, 7:] = IGNORE       # 패딩
        self.kl_mask = self.labels != IGNORE
        self.hard = torch.zeros(B, dtype=torch.bool)

    def teacher_from(self, logits):
        """위치 i의 토큰을 예측하는 분포(위치 i-1의 logit)에서 상위 K개."""
        shifted = torch.cat([logits[:, :1], logits[:, :-1]], 1)
        lp, ids = shifted.log_softmax(-1).topk(K)
        return {"teacher_ids": ids, "teacher_logprobs": lp, "kl_mask": self.kl_mask, "hard_label_only": self.hard}

    def soft(self, logits, teacher, labels=None):
        return kd_loss(logits, self.labels if labels is None else labels, 0.5, 0.5, **teacher)

    def test_kl_zero_when_identical(self):
        self.assertAlmostEqual(self.soft(self.logits, self.teacher_from(self.logits))["kl"].item(), 0, places=6)

    def test_kl_positive_when_different(self):
        kl = topk_kl(self.logits, *torch.randn(B, L, V).log_softmax(-1).topk(K)[::-1])
        self.assertTrue((kl > 0).all())

    def test_kl_matches_definition(self):
        t_lp, ids = torch.randn(V).double().log_softmax(-1).topk(K)
        s_lp = self.logits[0, 0].log_softmax(-1)[ids]   # 전체 log-prob를 모은 뒤 20개로 재정규화
        p, q = t_lp.exp() / t_lp.exp().sum(), s_lp.exp() / s_lp.exp().sum()
        self.assertAlmostEqual(topk_kl(self.logits[0, 0], ids, t_lp).item(), (p * (p / q).log()).sum().item(), places=5)

    def test_missing_candidates(self):
        t_lp, ids = torch.randn(V).log_softmax(-1).topk(K)
        t_lp[5:] = float("-inf")
        got = topk_kl(self.logits[0, 0], ids, t_lp)
        self.assertAlmostEqual(got.item(), topk_kl(self.logits[0, 0], ids[:5], t_lp[:5]).item(), places=6)

    def test_masked_positions_ignored(self):
        teacher = self.teacher_from(torch.randn(B, L, V, dtype=torch.float64))
        base = self.soft(self.logits, teacher)
        noisy, t2 = self.logits.clone(), dict(teacher)
        ignored = torch.cat([self.labels[:, 1:] == IGNORE, torch.ones(B, 1, dtype=torch.bool)], 1)
        noisy[ignored] = 1e3 * torch.randn(int(ignored.sum()), V, dtype=torch.float64)
        t2["teacher_logprobs"] = teacher["teacher_logprobs"].masked_fill(~self.kl_mask[..., None], -7.0)
        other = self.soft(noisy, t2)
        for k in ("loss", "ce", "kl"):
            self.assertAlmostEqual(base[k].item(), other[k].item(), places=6)

    def test_ce_matches_torch(self):
        got = kd_loss(self.logits, self.labels, 1.0, 0.0)
        rows = [F.cross_entropy(self.logits[b, :-1].float(), self.labels[b, 1:], ignore_index=IGNORE) for b in range(B)]
        self.assertAlmostEqual(got["loss"].item(), torch.stack(rows).mean().item(), places=5)
        self.assertIsNone(got["kl"])

    def test_soft_is_weighted_sum(self):
        r = self.soft(self.logits, self.teacher_from(torch.randn(B, L, V, dtype=torch.float64)))
        self.assertAlmostEqual(r["loss"].item(), 0.5 * r["ce"].item() + 0.5 * r["kl"].item(), places=5)

    def test_hard_label_only(self):
        teacher = self.teacher_from(torch.randn(B, L, V, dtype=torch.float64))
        one = {**teacher, "hard_label_only": torch.tensor([False, True, False])}
        one["teacher_logprobs"] = teacher["teacher_logprobs"].clone()
        one["teacher_logprobs"][1] = float("-inf")       # 실제 데이터처럼 teacher 분포가 없음
        x = self.logits.clone().requires_grad_()
        mixed = self.soft(x, one)
        mixed["loss"].backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        rows = []
        for b in range(B):
            ce_only = b == 1
            part = {k: v[b:b + 1] for k, v in teacher.items()}
            rows.append(kd_loss(self.logits[b:b + 1], self.labels[b:b + 1], 1.0, 0.0)["loss"] if ce_only
                        else self.soft(self.logits[b:b + 1], part, self.labels[b:b + 1])["loss"])
        self.assertAlmostEqual(mixed["loss"].item(), torch.stack(rows).mean().item(), places=5)
        every = self.soft(self.logits, {**teacher, "hard_label_only": torch.ones(B, dtype=torch.bool)})
        self.assertIsNone(every["kl"])
        self.assertAlmostEqual(every["loss"].item(), every["ce"].item(), places=6)

    def test_value_token_mask(self):
        # 값 토큰 = 7(true), 8(false). 마지막은 종료 토큰
        self.assertEqual(value_token_mask([1, 7, 2, 8, 3, 8, 9], {7, 8}, 3), [False, True, False, True, False, True, False])
        for wrong in ([1, 7, 2], [7, 8, 7, 8]):
            with self.assertRaises(ValueError):
                value_token_mask(wrong, {7, 8}, 3)

    def test_value_only_kl(self):
        teacher = self.teacher_from(torch.randn(B, L, V, dtype=torch.float64))
        values = torch.zeros(B, L, dtype=torch.bool)
        values[:, [4, 6]] = True
        only = {**teacher, "kl_mask": values}
        full, got = self.soft(self.logits, teacher), self.soft(self.logits, only)
        # KL은 값 위치(직전 위치의 logit)만의 평균, CE는 전체 target 그대로
        want = topk_kl(self.logits[:, [3, 5]], teacher["teacher_ids"][:, [4, 6]], teacher["teacher_logprobs"][:, [4, 6]])
        self.assertAlmostEqual(got["kl"].item(), want.mean(1).mean().item(), places=6)
        self.assertAlmostEqual(got["ce"].item(), full["ce"].item(), places=6)
        self.assertNotAlmostEqual(got["kl"].item(), full["kl"].item(), places=3)
        self.assertAlmostEqual(got["loss"].item(), 0.5 * got["ce"].item() + 0.5 * got["kl"].item(), places=5)
        # 값이 아닌 위치의 logit을 바꾸면 CE만 바뀐다
        changed = self.logits.clone()
        changed[:, 4] = torch.randn(B, V, dtype=torch.float64)
        other = self.soft(changed, only)
        self.assertAlmostEqual(other["kl"].item(), got["kl"].item(), places=6)
        self.assertNotAlmostEqual(other["ce"].item(), got["ce"].item(), places=3)


if __name__ == "__main__":
    unittest.main()
