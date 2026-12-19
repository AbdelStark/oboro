import PanelSchedule

/-! Separate the operational order from the multiplicities that pay for each receipt. -/
namespace ReceiptSchedule
open FieldStream (Block Tape)
open PanelSchedule
open CallOrder (Request)
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

inductive Run where
  | events (calls : Tape)
  | path (calls : Tape)
  | barrier (call : Request)

def events : Run → Tape
  | .events xs => xs
  | _ => []

def paths : Run → Tape
  | .path xs => xs
  | _ => []

def barriers : Run → Tape
  | .barrier x => [x]
  | _ => []

def emit : Run → Tape
  | .events xs | .path xs => xs
  | .barrier x => [x]

theorem split (rs : List Run) :
    bag (rs.flatMap emit) = bag (rs.flatMap events) + bag (rs.flatMap paths) +
      bag (rs.flatMap barriers) := by
  induction rs with
  | nil => simp [empty]
  | cons r rs ih =>
    simp only [List.flatMap_cons,join,ih]
    cases r <;> simp only [emit,events,paths,barriers,empty,zero_add] <;> ac_rfl

structure Plan where
  d : PanelStream.Tile
  request : ℕ → Request
  start : Tape
  cohorts : List Cohort
  beforeFrames : Tape
  runs : List Run

def expected (p : Plan) (r : Route) :=
  front p.d p.request p.start p.cohorts r ++ p.beforeFrames ++
    (panels p.cohorts).map claims ++ p.runs.flatMap emit

def check (p : Plan) (r : Route) (actual : Tape) :=
  decide (actual = expected p r)

def messages (p : Plan) :=
  p.start ++ p.cohorts.flatMap Cohort.after ++ p.beforeFrames ++ p.runs.flatMap events

def receipt (p : Plan) :=
  PanelStream.inputs p.d (panels p.cohorts) ++ messages p ++
    p.runs.flatMap paths ++ p.runs.flatMap barriers

def extras (p : Plan) (r : Route) :=
  requests p.request 0 (panels p.cohorts) ++ (panels p.cohorts).map claims ++
    repeats p.d (panels p.cohorts) r

def cost : Route → ℕ
  | .shared => 320
  | .direct => 479

theorem charges (p : Plan) (r : Route) (full : (panels p.cohorts).length = 160) :
    (extras p r).length = cost r := by
  cases r <;> simp [extras,count,repeats,full,cost]

theorem account (p : Plan) (r : Route) (full : (panels p.cohorts).length = 160) :
    (expected p r).Perm (receipt p ++ extras p r) := by
  apply Multiset.coe_eq_coe.mp
  change bag (expected p r) = bag (receipt p ++ extras p r)
  simp only [expected,receipt,extras,messages,join,opened _ _ _ _ _ full,split]
  ac_rfl

abbrev Mark := Fin 336 × Request

def tag (i : Fin 336) (x : Mark) := decide (x.1 = i)

def select (xs : List Mark) (i : Fin 336) := (xs.filter (tag i)).map Prod.snd

theorem distinct {is : List (Fin 336)} (unique : is.Nodup) (xs : List Mark) :
    (is.flatMap (select xs)).Subperm (xs.map Prod.snd) := by
  induction is generalizing xs with
  | nil => exact (List.nil_sublist _).subperm
  | cons i is ih =>
    obtain ⟨avoid,tail⟩ := List.nodup_cons.mp unique
    let ys := xs.filter fun x => !(tag i x)
    have cut : (select xs i ++ ys.map Prod.snd).Perm (xs.map Prod.snd) := by
      simpa only [List.map_append,select,ys] using (List.filter_append_perm (tag i) xs).map Prod.snd
    have same : is.flatMap (select xs) = is.flatMap (select ys) := by
      rw [List.flatMap_def,List.flatMap_def]
      apply congrArg List.flatten
      apply List.map_congr_left
      intro j hj
      have ne : j ≠ i := fun eq => avoid (eq ▸ hj)
      unfold select ys
      rw [List.filter_filter]
      congr 2
      funext x
      by_cases yes : x.1 = j
      · simp [tag,yes,ne]
      · simp [tag,yes]
    rw [List.flatMap_cons,same]
    exact ((List.Subperm.refl _).append (ih tail ys)).trans cut.subperm

open CallOrder (Batch sequence)
def native (v : Batch) := (v.steps.filter fun x => x.1.isSome).map Prod.snd

theorem ordered {v : Batch} {xs : List Mark} (tagged : (xs.map Prod.snd).Sublist (native v))
    (i : Fin 336) : (select xs i).Sublist (sequence v) :=
  ((List.filter_sublist.map Prod.snd).trans tagged).trans (List.filter_sublist.map Prod.snd)

open SessionInputs (Files Pins)
open SessionScan (Reports)
open QueryStream (Hash)
open JointInputs (History)
open TileInputs (Tile)
variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {files : WeightRows.Files}
    {db : History} {ts : Fin 336 → Tile} {hash : Hash}

def billed (rs : Reports a p files h db ts hash) (i : Fin 336) :=
  (rs i).rows ++ (rs i).events ++ (rs i).paths ++ (rs i).barriers

structure Matches (rs : Reports a p files h db ts hash) (v : Batch) (xs : List Mark)
    (plan : Fin 336 → Plan) (route : Fin 336 → Route) : Prop where
  tagged : (xs.map Prod.snd).Sublist (native v)
  panelsOK : ∀ i, (panels (plan i).cohorts).length = 160
  rows : ∀ i, PanelStream.inputs (plan i).d (panels (plan i).cohorts) = (rs i).rows
  transcript : ∀ i, messages (plan i) = (rs i).events
  pathsOK : ∀ i, (plan i).runs.flatMap paths = (rs i).paths
  barriersOK : ∀ i, (plan i).runs.flatMap barriers = (rs i).barriers
  order : ∀ i, check (plan i) (route i) (select xs i) = true

variable {rs : Reports a p files h db ts hash} {v : Batch} {xs : List Mark}
    {plan : Fin 336 → Plan} {route : Fin 336 → Route}

theorem exactBill (good : Matches rs v xs plan route) (i : Fin 336) :
    (select xs i).Perm (billed rs i ++ extras (plan i) (route i)) := by
  have eq := of_decide_eq_true (good.order i)
  have same := account (plan i) (route i) (good.panelsOK i)
  rw [receipt,good.rows,good.transcript,good.pathsOK,good.barriersOK] at same
  exact eq.symm ▸ same

theorem lengths (good : Matches rs v xs plan route) (i : Fin 336) :
    (select xs i).length = (billed rs i).length + cost (route i) := by
  rw [(exactBill good i).length_eq,List.length_append,charges _ _ (good.panelsOK i)]

theorem charged (good : Matches rs v xs plan route) :
    ((List.finRange 336).flatMap fun i => billed rs i ++ extras (plan i) (route i)).Subperm
      (native v) := by
  refine List.Subperm.trans ?_ ((distinct (List.nodup_finRange _) xs).trans good.tagged.subperm)
  generalize List.finRange 336 = is
  induction is with
  | nil => exact List.Subperm.refl _
  | cons i is ih =>
    rw [List.flatMap_cons,List.flatMap_cons]
    exact (exactBill good i).symm.subperm.append ih

end
end ReceiptSchedule
