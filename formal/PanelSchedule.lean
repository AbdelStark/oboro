import SessionEntry

/-! Resolve each panel into native reads, retaining repeated inputs and answers. -/
namespace PanelSchedule
open FieldStream (Block Tape)
open PanelStream (Panel Tile)
open CallOrder (Request)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def bag (xs : Tape) : Multiset Request := xs

theorem join (xs ys : Tape) : bag (xs ++ ys) = bag xs + bag ys := rfl

theorem put (x : Request) (xs : Tape) : bag (x::xs) = bag [x] + bag xs := rfl

theorem empty : bag [] = 0 := rfl

def anchor (d : Tile) : Request := (PanelStream.descriptor d,d.anchor)
def context (d : Tile) (p : Panel) : Request := (PanelStream.context d p,p.context)
def claims (p : Panel) : Request := (p.frame,p.claims)
def rows (p : Panel) : Tape := p.rows.map fun r => (r.input,r.hash)

/-- The native reader hashes the corresponding request before each group. -/
def prepare (d : Tile) (req : ℕ → Request) : ℕ → List Panel → Tape
  | _, [] => []
  | i, p::ps => req (i/32)::(PanelStream.group d i,p.group)::prepare d req (i+1) ps

def requests (req : ℕ → Request) : ℕ → List Panel → Tape
  | _, [] => []
  | i, _::ps => req (i/32)::requests req (i+1) ps

theorem count (req : ℕ → Request) (i : ℕ) (ps : List Panel) :
    (requests req i ps).length = ps.length := by
  induction ps generalizing i <;> simp [requests, *]

theorem parts (d : Tile) (req : ℕ → Request) (i : ℕ) (ps : List Panel) :
    bag (prepare d req i ps) + bag (ps.flatMap rows) + bag (ps.map (context d)) +
      bag (ps.map claims) =
    bag (PanelStream.calls d i ps) + bag (requests req i ps) := by
  induction ps generalizing i with
  | nil => simp [prepare,requests,PanelStream.calls,empty]
  | cons p ps ih =>
    rw [prepare,requests,PanelStream.calls,List.flatMap_cons,List.map_cons,List.map_cons,
      join (rows p),join (PanelStream.messages d i p),put,put _ (prepare d req (i+1) ps),put (context d p),put (claims p),
      put (req (i/32)) (requests req (i+1) ps)]
    change _ = bag ((PanelStream.group d i,p.group)::context d p::claims p::rows p) + _ + _
    rw [put _ (context d p::claims p::rows p), put _ (claims p::rows p), put _ (rows p)]
    have step := ih (i+1)
    conv_rhs => rw [add_assoc,add_left_comm _ (bag [req (i/32)]),← step]
    ac_rfl

structure Cohort where
  panels : List Panel
  after : Tape

def panels (cs : List Cohort) := cs.flatMap Cohort.panels

def scan (d : Tile) (ps : List Panel) : Tape :=
  ps.flatMap fun p => anchor d :: (rows p ++ [context d p])

def read (d : Tile) (cs : List Cohort) : Tape :=
  cs.flatMap fun c => scan d c.panels ++ c.panels.map claims ++ c.after

theorem scanned (d : Tile) (ps : List Panel) :
    bag (scan d ps) = bag (List.replicate ps.length (anchor d)) +
      bag (ps.flatMap rows) + bag (ps.map (context d)) := by
  induction ps with
  | nil => simp [scan,empty]
  | cons p ps ih =>
    rw [scan,List.flatMap_cons,join,put _ (rows p ++ [context d p]),join (rows p),
      ← scan,ih,List.length_cons,List.replicate_succ,List.flatMap_cons,List.map_cons,
      put _ (List.replicate ..),join (rows p),put _ (ps.map _)]
    simp only [add_assoc,add_left_comm,add_comm]

theorem collected (d : Tile) (cs : List Cohort) :
    bag (read d cs) = bag (scan d (panels cs)) +
      bag ((panels cs).map claims) + bag (cs.flatMap Cohort.after) := by
  induction cs with
  | nil => simp [panels,scan,read,empty]
  | cons c cs ih =>
    have step : panels (c::cs) = c.panels ++ panels cs := List.flatMap_cons
    have split : scan d (c.panels ++ panels cs) = scan d c.panels ++ scan d (panels cs) :=
      List.flatMap_append
    rw [read,List.flatMap_cons,← read,join,ih,join,join,step,split,
      List.map_append,List.flatMap_cons,join,join,join]
    ac_rfl

inductive Route where
  | direct
  | shared

def front (d : Tile) (req : ℕ → Request) (start : Tape) (cs : List Cohort) : Route → Tape
  | .direct => prepare d req 0 (panels cs) ++ start ++ read d cs
  | .shared => (panels cs).flatMap rows ++ prepare d req 0 (panels cs) ++
      [anchor d] ++ (panels cs).map (context d) ++ (panels cs).map claims ++
      start ++ cs.flatMap Cohort.after

def repeats (d : Tile) (ps : List Panel) : Route → Tape
  | .direct => List.replicate (ps.length - 1) (anchor d)
  | .shared => []

theorem first (d : Tile) {ps : List Panel} (full : ps.length = 160) :
    bag (List.replicate ps.length (anchor d)) = bag [anchor d] + bag (repeats d ps .direct) := by
  rw [repeats,full]
  exact put _ _

theorem opened (d : Tile) (req : ℕ → Request) (start : Tape) (cs : List Cohort)
    (route : Route) (full : (panels cs).length = 160) :
    bag (front d req start cs route) =
    bag (PanelStream.inputs d (panels cs)) + bag (start ++ cs.flatMap Cohort.after) +
    bag (requests req 0 (panels cs)) + bag (repeats d (panels cs) route) := by
  have inputEq : PanelStream.inputs d (panels cs) = anchor d :: PanelStream.calls d 0 (panels cs) := rfl
  rw [inputEq,put,join]
  have ticket := parts d req 0 (panels cs)
  have rearrange (a b c e : Multiset Request) : a + b + c + e = a + (b + e) + c := by ac_rfl
  rw [rearrange _ _ _ (bag (requests ..)),← ticket]
  cases route with
  | direct =>
    rw [front,join,join,collected,scanned,first d full]
    ac_rfl
  | shared =>
    simp only [front,join,repeats,empty,add_zero]
    ac_rfl

end
end PanelSchedule
