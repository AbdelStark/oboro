import ArchiveSession

/-! Composition for ReplayStripe::LAYERS = 4. Each lane advances
its own history exactly once before the next row. -/
namespace FourLayers
open CausalEvaluation (Graph)
open GroupReplay (Stripe row serial greedy complete)
open ArchiveReplay (chain)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {A B R H : Type}

abbrev Four (H : Type) := H × H × H × H

def flat (xs : List (Four H)) : List H :=
  xs.flatMap (fun x => [x.1,x.2.1,x.2.2.1,x.2.2.2])

theorem count (xs : List (Four H)) : (flat xs).length = 4 * xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (_::_::_::_::flat xs).length = _
    simp only [List.length_cons,ih]
    omega

def pack (p : Four (Stripe R H)) : Stripe R (Four H) :=
  fun x h =>
    chain (p.1 x h.1) fun a =>
    chain (p.2.1 a.1 h.2.1) fun b =>
    chain (p.2.2.1 b.1 h.2.2.1) fun c =>
    chain (p.2.2.2 c.1 h.2.2.2) fun d =>
    .finish (d.1,a.2,b.2,c.2,d.2)

theorem bind (g : Graph A) (f : A → Graph B) :
    CausalEvaluation.exact (chain g f) =
      (CausalEvaluation.exact g).bind (fun x => CausalEvaluation.exact (f x)) := by
  induction g with
  | finish a => rfl
  | ask e k ih =>
    rw [chain,CausalEvaluation.exact,CausalEvaluation.exact,Option.bind_assoc]
    simp only [ih]

theorem four {p : Four (Stripe R H)} {x y : R} {h t : Four H}
    (ev : CausalEvaluation.exact (pack p x h) = some (y,t)) :
    ∃ a b c, CausalEvaluation.exact (p.1 x h.1) = some (a,t.1) ∧
      CausalEvaluation.exact (p.2.1 a h.2.1) = some (b,t.2.1) ∧
      CausalEvaluation.exact (p.2.2.1 b h.2.2.1) = some (c,t.2.2.1) ∧
      CausalEvaluation.exact (p.2.2.2 c h.2.2.2) = some (y,t.2.2.2) := by
  simp only [pack,bind,CausalEvaluation.exact,Option.bind_eq_some_iff,Prod.exists,
    Option.some.injEq,Prod.mk.injEq] at ev
  obtain ⟨a,u,e1,b,v,e2,c,w,e3,d,q,e4,rfl,rfl⟩ := ev
  exact ⟨a,b,c,e1,e2,e3,e4⟩

variable {ps : List (Four (Stripe R H))} {hs ts : List (Four H)} {x y : R}
    {xs ys : List R}

theorem one (ev : row (ps.map pack) hs x = some (y,ts)) :
    row (flat ps) (flat hs) x = some (y,flat ts) := by
  induction ps generalizing hs ts x with
  | nil =>
    cases hs with
    | nil => cases ev; rfl
    | cons => cases ev
  | cons p ps ih =>
    cases hs with
    | nil => cases ev
    | cons h hs =>
      rw [List.map_cons,row] at ev
      simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
        Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
      obtain ⟨mid,ta,tb,tc,td,head,_,tail,endRow,rfl,rfl⟩ := ev
      obtain ⟨a,b,c,one,two,three,last⟩ := four head
      change row (p.1::p.2.1::p.2.2.1::p.2.2.2::flat ps)
        (h.1::h.2.1::h.2.2.1::h.2.2.2::flat hs) x = _
      simp only [row,Option.bind_eq_bind,one,two,three,last,Option.bind_some,ih endRow]
      rfl

theorem prompt (ev : serial (ps.map pack) hs xs = some (ys,ts)) :
    serial (flat ps) (flat hs) xs = some (ys,flat ts) := by
  induction xs generalizing hs ys with
  | nil => cases ev; rfl
  | cons x xs ih =>
    rw [serial] at ev
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
    obtain ⟨_,mid,a,_,_,b,rfl,rfl⟩ := ev
    simp only [serial,Option.bind_eq_bind,Option.bind_some,one a,ih b]
    rfl

theorem reply {feed : R → R} {n : ℕ}
    (ev : greedy (ps.map pack) feed hs x n = some (ys,ts)) :
    greedy (flat ps) feed (flat hs) x n = some (ys,flat ts) := by
  induction n generalizing hs x ys with
  | zero => cases ev; rfl
  | succ n ih =>
    rw [greedy] at ev
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
    obtain ⟨_,mid,a,_,_,b,rfl,rfl⟩ := ev
    simp only [greedy,Option.bind_eq_bind,Option.bind_some,one a,ih b]
    rfl

theorem session {feed : R → R} {n : ℕ}
    (ev : complete (ps.map pack) feed hs xs x n = some (ys,ts)) :
    complete (flat ps) feed (flat hs) xs x n = some (ys,flat ts) := by
  simp only [complete,Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
    Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
  obtain ⟨_,mid,a,_,_,b,rfl,rfl⟩ := ev
  simp only [complete,Option.bind_eq_bind,Option.bind_some,prompt a,reply b]
  rfl

open ArchiveSession (Program Trace Audit)
open ReplyFeedback (start)
open FrozenRelease (token)
open JointInputs (History)
open FrozenDecoder (Source)
open ArchiveTape (Session)

theorem ordered {src : Fin 336 → Source} {tape : History} {s : Session src tape}
    {n : ℕ} {p : Program s n R (Four H)} {traces : ∀ b, Trace s p b}
    (good : Audit s p traces) (program : p.steps = ps.map pack)
    (layers : ps.length = 8) (b : Fin 5) :
    (flat ps).length = 32 ∧
    complete (flat ps) (start p.init p.w ∘ token p.logits) (flat p.fresh)
      ((traces b).pre.map (start p.init p.w)) (start p.init p.w (traces b).last) 512 =
      some ((traces b).output.flatten,flat (traces b).ts) := by
  refine ⟨by rw [count,layers],session ?_⟩
  rw [← program]
  exact (good.2.1 b).1

end
end FourLayers
