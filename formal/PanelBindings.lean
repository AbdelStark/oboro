import PanelMessages

/-! Derive the paired raw hash records from the same constrained transcript
that feeds the mixing and product readers. -/
namespace PanelBindings
open PanelStream (Tile Panel)
open PanelMessages (anchor same bytes context)
open PrefixStream (Request Item)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log fits)
open WireOctets (view)
open JointInputs (History)
open FrozenDecoder (Source)
open CanonicalPanels (Recorded)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def framed (e : Request) :=
  ∃ h v k, e.1.size < 2^64 ∧ e.2.1.size < 2^64 ∧
    PrefixStream.accepts .context h k e.1 = true ∧
    PrefixStream.accepts .claims v (k+1) e.2.1 = true

variable {l t : Tape} {h last : Block} {n : ℕ} {es : List Request}

theorem parsed (is : List Item) (room : fits l)
    (ok : PrefixStream.parse is h n l = some (es,last,t)) :
    ∀ e ∈ es, framed e := by
  induction is generalizing l h n es with
  | nil =>
    rw [PrefixStream.parse] at ok
    cases ok
    simp
  | cons op todo ih =>
    cases op with
    | single k =>
      match l with
      | [] => contradiction
      | (x,v)::s =>
        rw [PrefixStream.parse] at ok
        split at ok
        · exact ih (fun z hz => room z (List.mem_cons_of_mem _ hz)) ok
        · contradiction
    | pair count =>
      match l with
      | [] | [_] => simp [PrefixStream.parse] at ok
      | (x,v)::(y,u)::s =>
        rw [PrefixStream.parse] at ok
        split at ok
        next valid =>
          simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at ok
          obtain ⟨⟨more,w,r⟩,left,rfl,rfl,rfl⟩ := ok
          intro e member
          rcases List.mem_cons.mp member with rfl|later
          · exact ⟨h,v,n,room (x,v) List.mem_cons_self,room (y,u)
              (List.mem_cons_of_mem _ List.mem_cons_self),Bool.and_eq_true_iff.mp valid⟩
          · exact ih (fun z hz => room z
              (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hz))) left e later
        next => contradiction

theorem data {x : ByteArray} {u : Block} {op : PrefixStream.Op}
    (room : x.size < 2^64)
    (kind : op = .context ∨ op = .claims)
    (valid : PrefixStream.accepts op h n x = true)
    (pin : PanelStream.tail x = u.val) :
    (key x).val = (JointInputs.message (digest h) n op.label (digest u)).wire := by
  unfold PrefixStream.accepts at valid
  obtain ⟨_,_,eq⟩ := of_decide_eq_true valid
  have empty : op.expected = none := by rcases kind with rfl|rfl <;> rfl
  have tag : view op.tag.toUTF8 = JointPrefix.ascii "data" := by
    rcases kind with rfl|rfl <;> exact (PrefixEvents.labels _).1
  have addr : (key x).val = view x := ChallengeReplay.at_key room
  change x = IndexStream.event h (n+1) _ _ (op.expected.getD (PanelStream.tail x)) at eq
  rw [pin,empty,Option.getD_none] at eq
  rw [addr,eq,IndexEvents.frame,tag,(PrefixEvents.labels op).2.1,ChallengeFrames.block]
  rfl

variable {d : Tile} {s : Source} {db : History} {ps : List Panel} {i : ℕ}

def registered (d : Tile) (db : History) :=
  (PanelStream.descriptor d).size < 2^64 ∧
  (key (PanelStream.descriptor d),digest d.anchor) ∈ db

theorem single {e : Request} {p : Panel}
    (agree : same d s) (reg : registered d db)
    (ready : framed e)
    (link : e.2.2 = p.rows.length ∧ PanelStream.tail e.1 = p.context.val ∧
      PanelStream.tail e.2.1 = p.claims.val)
    (room : fits (PanelStream.messages d i p))
    (seen : log (PanelStream.messages d i p) ⊆ db) :
    ∃ item : Recorded s (anchor d) db (PrefixReplay.request e) (bytes d p),
      item.context = context d p := by
  obtain ⟨a,b,k,x,y,first,second⟩ := ready
  obtain ⟨count,c,f⟩ := link
  obtain ⟨head,seenC,seenF,rows,_⟩ := PanelMessages.checked room seen
  have n : (PrefixReplay.request e).count = (context d p).rows.length := by
    simpa only [PrefixReplay.request,context,List.length_map] using count
  have left := data (op := .context) (h := a) (n := k) (u := p.context) x (.inl rfl) first c
  have right := data (op := .claims) (h := b) (n := k+1) (u := p.claims) y (.inr rfl) second f
  have desc : (bytes d p).anchor.val = CanonicalPanels.payload s (anchor d) :=
    (ChallengeReplay.at_key reg.1).trans (PanelMessages.descriptor d agree)
  exact ⟨⟨context d p,head,n,desc,
    digest a,digest b,k,digest p.context,digest p.claims,
    left,right,seenC,seenF,reg.2,rows⟩,rfl⟩

def entry (d : Tile) (s : Source) (db : History) (e : Request) (p : Panel) :=
  ∃ item : Recorded s (anchor d) db (PrefixReplay.request e) (bytes d p),
    item.context = context d p

theorem panels (agree : same d s) (reg : registered d db)
    (ready : ∀ e ∈ es, framed e)
    (link : PanelStream.links es ps = true)
    (room : fits (PanelStream.calls d i ps))
    (seen : log (PanelStream.calls d i ps) ⊆ db) :
    List.Forall₂ (entry d s db) es ps := by
  induction ps generalizing i es with
  | nil =>
    cases es with
    | nil => exact .nil
    | cons => contradiction
  | cons p ps ih =>
    cases es with
    | nil => contradiction
    | cons e es =>
      simp only [PanelStream.links,Bool.and_eq_true,decide_eq_true_eq] at link
      rw [PanelStream.calls] at room
      rw [PanelStream.calls,log,List.map_append,List.append_subset] at seen
      exact .cons (single agree reg (ready e List.mem_cons_self) link.1
        (fun z hz => room z (List.mem_append_left _ hz)) seen.1)
        (ih (fun z hz => ready z (List.mem_cons_of_mem _ hz)) link.2
          (fun z hz => room z (List.mem_append_right _ hz)) seen.2)

theorem checked (agree : same d s)
    (valid : fits l) (ok : PanelStream.check d ps l = some (es,last,t))
    (room : fits (PanelStream.inputs d ps)) (seen : log (PanelStream.inputs d ps) ⊆ db) :
    List.Forall₂ (entry d s db) es ps ∧ es.length = 160 ∧ ps.length = 160 ∧
      (ps.map (fun p => p.rows.length)).sum = 5115 := by
  obtain ⟨start,_,_,link⟩ := PanelStream.checked ok
  obtain ⟨_,_,_,_,count,total⟩ := PrefixReplay.checked valid start
  obtain ⟨v,u,rfl,go⟩ := PrefixStream.start start
  have ready := parsed PrefixStream.schedule
    (fun z hz => valid z (List.mem_cons_of_mem _ hz)) go
  rw [PanelStream.inputs,log,List.map_cons,List.cons_subset] at seen
  have reg : registered d db := ⟨room _ List.mem_cons_self,seen.1⟩
  have pairs := panels (i := 0) agree reg ready link
    (fun z hz => room z (List.mem_cons_of_mem _ hz)) seen.2
  refine ⟨pairs,count,pairs.length_eq.symm.trans count,?_⟩
  have counts : (es.map PrefixReplay.request).map JointInputs.Request.count =
      ps.map (fun p => p.rows.length) := by
    clear * - pairs
    induction pairs with
    | nil => rfl
    | cons eq _ ih =>
      obtain ⟨item,pin⟩ := eq
      have n := item.count
      rw [pin,context,List.length_map] at n
      simp only [List.map_cons,n,ih]
  rwa [← counts]

end
end PanelBindings
