import OrdinaryCalls

/-! No quantum-record padding in the receiver statement. A completed
verification uses only its own subhistory of the classical records. -/
namespace HistorySupport
open OracleAddress HashDependencies
open JointInputs (History Attached)
open AuthenticatedGraph (Broken Alias)
open CausalEvaluation (Failure Accepted VerifiedTile)
open QueryFrames (Blocks Draw RawRead Level End Opening)
open OpeningReplay (Queries Width State)
open OrdinaryCalls (Keeps)
open M31Tower (E16)
open RowBindings (Index)
noncomputable section
set_option maxHeartbeats 1300000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {t u d e : History} {m : Fin 4} {q : Queries m}

theorem collision (full : t ⊆ u) : Alias t → Alias u := by
  rintro ⟨x,y,v,a,b,ne⟩
  exact ⟨x,y,v,full a,full b,ne⟩

private theorem attached (sub : d ⊆ e) {r : JointInputs.Request} {b : JointInputs.Bytes}
    (read : Attached d r b) : Attached e r b :=
  ⟨sub read.context,sub read.frame,sub read.anchor,read.size,fun i => sub (read.inputs i)⟩

private theorem raw {P : Type} {r : JointInputs.Read P} {v : P}
    (sub : d ⊆ e) (h : RawRead d r v) : RawRead e r v :=
  fun s => (h s).grow s sub

theorem broken (sub : d ⊆ e) : Broken d → Broken e := by
  have keep : Keeps d e := fun _ _ _ mem => sub mem
  rintro (⟨P,r,u,v,a,b,ne⟩|⟨past,p,rs,x,y,a,b,ne⟩|⟨s,n,r,root,x,y,qs,i,a,b,mem,ne⟩)
  · exact .inl ⟨P,r,u,v,raw sub a,raw sub b,ne⟩
  · exact .inr (.inl ⟨past,List.Subset.trans p sub,rs,x,y,a,b.imp fun _ _ => attached sub,ne⟩)
  · exact .inr (.inr ⟨s,n,r,root,x,y,qs,i,OrdinaryCalls.base keep a,
      OrdinaryCalls.base keep b,mem,ne⟩)

private theorem blocks {n : ℕ} {a b : Digest} {xs : List (Index (Width m))}
    (full : t ⊆ u) (seen : Blocks t q n a xs b) : Blocks u q n a xs b := by
  induction seen with
  | last y z h => exact .last y z (full h)
  | step y z h _ ih => exact .step y z (full h) ih

private theorem draw {xs : List (Index (Width m))} {v : Digest}
    (full : t ⊆ u) (seen : Draw t q xs v) : Draw u q xs v := by
  obtain ⟨ys,b,p⟩ := seen
  exact ⟨ys,blocks full b,p⟩

variable {src k limit : ℕ} {prev last : Digest}

private theorem level {l : Fin 3} {j : ℕ} {a : State Address E16 l.castSucc (j+1+4)}
    {b : State Address E16 l.succ (j+1)} (full : t ⊆ u) (sub : d ⊆ e)
    (ok : Level t d src l a prev k b last limit) : Level u e src l a prev k b last limit := by
  cases ok with
  | intro q plan out vs β zs value y z x a w v h c last j limit used log barrier mem
      root idx queried ds ok seen symbol encoded known mix polys tail =>
    exact .intro q plan out vs β zs value y z x a w v h c last j limit used log barrier
      (sub mem) (sub root) idx (sub queried) (draw full ds) ok (sub seen) (sub symbol)
      encoded (fun i => raw sub (known i)) mix polys (List.Subset.trans tail sub)

private theorem finish {a : State Address E16 3 6} (full : t ⊆ u) (sub : d ⊆ e)
    (ok : End t d a prev k) : End u e a prev k := by
  cases ok with
  | intro q plan out y z x v barrier mem root idx queried ds ok known =>
    exact .intro q plan out y z x v barrier (sub mem) (sub root) idx (sub queried)
      (draw full ds) ok (fun i => raw sub (known i))

theorem opening {a : PcsReplay.Initial} (full : t ⊆ u) (sub : d ⊆ e)
    (ok : Opening t d src a prev k) : Opening u e src a prev k := by
  obtain ⟨_,_,_,_,_,_,_,_,_,l,r,s,h⟩ := ok
  exact ⟨_,_,_,_,_,_,_,_,_,level full sub l,level full sub r,level full sub s,finish full sub h⟩

variable {ids : IndexedParser.SourceId} {f : DecodedProjection.DecodeTile}

theorem verified {x : DecodedProjection.Tile} (full : t ⊆ u) (sub : d ⊆ e)
    (ok : VerifiedTile ids f t d x) : VerifiedTile ids f u e x := by
  obtain ⟨i,past,rs,v,bs,claim,p,header,seen,reading,product,mem,last⟩ := ok
  exact ⟨i,past,rs,v,bs,claim,List.Subset.trans p sub,header,
    seen.imp fun _ _ => attached sub,reading,product,List.Subset.trans mem sub,
    opening full sub last⟩

private theorem accepted {R : Type} {g : CausalEvaluation.Graph R} {v : R}
    (full : t ⊆ u) (sub : d ⊆ e) (ok : Accepted ids f t d g v) :
    Accepted ids f u e g v := by
  induction ok with
  | finish v => exact .finish v
  | ask h _ ih =>
    obtain ⟨x,yes,val⟩ := h
    exact .ask ⟨x,verified full sub yes,val⟩ ih

theorem failure (full : t ⊆ u) (sub : d ⊆ e) :
    Failure ids f t d → Failure ids f u e := by
  rintro (⟨R,g,x,ok,bad⟩ | ⟨x,ok,bad⟩)
  · exact .inl ⟨R,g,x,accepted full sub ok,bad⟩
  · exact .inr ⟨x,verified full sub ok,bad⟩

/-- A single restriction suffices for all tile, path and release checks. -/
def Safe (ids : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile) (t : History) :=
  Functional t ∧ ¬ Alias t ∧
  ∃ d, Keeps t d ∧ d ⊆ t ∧ ¬ Broken d ∧ ¬ Failure ids f t d

theorem restrict (ok : Safe ids f u) (full : t ⊆ u) : Safe ids f t := by
  classical
  obtain ⟨fn,clean,e,kept,_,parallel,safe⟩ := ok
  let d := e.filter (fun x => decide (x ∈ t))
  have sub : d ⊆ e := fun _ h => (List.mem_filter.mp h).1
  refine ⟨fun a l b r => fn a (full l) b (full r),fun bad => clean (collision full bad),d,?_,?_,
    fun bad => parallel (broken sub bad),fun bad => safe (failure full sub bad)⟩
  · intro x v ordinary mem
    exact List.mem_filter.mpr ⟨kept ordinary (full mem),decide_eq_true mem⟩
  · exact fun _ h => of_decide_eq_true (List.mem_filter.mp h).2

open LoggedOracle (Inputs saved firstSlot)
theorem support {W : Type} (a : Inputs W)
    (fn : Functional (List.ofFn fun i => saved firstSlot.isLt i a))
    (ok : ¬ AuthenticatedGraph.win ids f a) :
    Safe ids f (List.ofFn fun i => saved firstSlot.isLt i a) :=
  ⟨fn,fun z => ok (.inl z),_,OrdinaryCalls.on_tape _ firstSlot a,
    OrdinaryCalls.subset _ firstSlot a,fun z => ok (.inr (.inl z)),fun z => ok (.inr (.inr z))⟩


end
end HistorySupport
