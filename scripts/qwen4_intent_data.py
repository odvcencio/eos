"""Paired semantic routing on two equally valid three-hop evidence chains."""
import argparse
import datetime
import json
from pathlib import Path
import random
import re

from qwen4_semantic_data import (ACTIVE, FIELDS, FORMAT, INACTIVE, ROLES, STYLES, Row,
                                 manifest, pairs, parse, render, verified_chain)

CHANNELS = ("mainline", "sandbox")
# Each pair of questions differs only in the requested use. Both have the
# same user-visible project, archive, output schema, and valid record status.
INTENTS = {
    "train": [
        ("the build running in production", "the build running in test"),
        ("the official edition", "the experimental edition"),
        ("the stable release", "the prototype release"),
        ("the live service", "the staging service"),
        ("the public deployment", "the internal deployment"),
        ("the copy used by paying customers", "the copy used by testers"),
        ("the real installation", "the simulated installation"),
        ("the primary delivery path", "the trial delivery path"),
        ("the version shipped to users", "the version reserved for experiments"),
        ("the field release", "the lab release"),
        ("the customer environment", "the development environment"),
        ("the system processing real traffic", "the system processing mock traffic"),
        ("the general availability version", "the preview version"),
        ("what customers use today", "what engineers use for testing"),
        ("the service on real data", "the service on dummy data"),
        ("the production deployment", "the isolated testing deployment"),
    ],
    "validation": [
        ("the branch handling live orders", "the branch handling practice orders"),
        ("the standard distribution", "the exploratory distribution"),
        ("the software deployed to the public", "the software deployed to QA"),
        ("the copy serving actual clients", "the copy for offline tests"),
    ],
    "dev": [
        ("the build cleared for sale", "the build held for trials"),
        ("the channel on the public site", "the channel in a test harness"),
        ("the version that runs the business", "the version for dry runs"),
        ("the branch for real transactions", "the branch for rehearsals"),
    ],
    "test": [
        ("the release available to everyone", "the release for private evaluation"),
        ("the system serving shoppers", "the system for QA exercises"),
        ("the build now in daily use", "the build still undergoing testing"),
        ("the deployment handling genuine payments", "the deployment handling fake payments"),
        ("the path used for normal business", "the path used to try changes safely"),
        ("the edition customers can download", "the edition developers can play with"),
        ("the site facing the outside world", "the site for internal testing"),
        ("the branch powering the actual product", "the branch for isolated experiments"),
        ("the copy in service right now", "the copy in a validation lab"),
        ("the operational environment", "the practice environment"),
    ],
}
COUNTS = {"train": 64, "dev": 16, "test": 100}
FIT_PAIRS = 48
REPLICATION = "replication"
CONTRAST = "contrast"
TRANSFER = "transfer"
GENERALIZATION = "generalization"
UNSEEN = "unseen"
DISTANT = "distant"
CONSEQUENCES = "consequences"
ACCESS = "access"
HANDOFF = "handoff"
DISPATCH = "dispatch"
BLIND = (REPLICATION, CONTRAST, TRANSFER, GENERALIZATION, UNSEEN, DISTANT, CONSEQUENCES, ACCESS, HANDOFF, DISPATCH)
CONTRAST_TEMPLATES = (
    "Select {A} over {B}",
    "{B} should be skipped in favor of {A}",
    "Prefer {A} rather than {B}",
    "Disregard {B} and follow {A}",
    "Go with {A} instead of {B}",
    "Leave out {B} and take {A}",
    "Use {A} but exclude {B}",
    "{B} is irrelevant so choose {A}",
    "Keep {A} and disregard {B}",
    "Pass over {B} and pick {A}",
)

# Five domains with ten single instructions and ten matched swaps each.
GENERALIZATION_CONTRAST_TEMPLATES = (
    "{B} is off limits so base the answer on {A}",
    "Rule {B} out altogether and draw exclusively on {A}",
    "Set {B} aside entirely before turning to {A}",
    "Treat {B} as inadmissible and ground the reply in {A}",
    "{B} contributes nothing here so anchor every claim in {A}",
    "{A} alone is admissible while {B} is barred",
    "Trace every claim to {A} and never to {B}",
    "Draw solely from {A} leaving {B} wholly unusable",
    "{A} is the sole admissible source with {B} excluded",
    "Place sole reliance on {A} and give {B} no role",
)

# Ten additional comparison templates for the unseen split.
UNSEEN_CONTRAST_TEMPLATES = (
    "{B} cannot support any part of the answer and every part must instead be supported by {A}",
    "No part of the response may draw on {B} and the whole response must draw only on {A}",
    "Although {B} might appear relevant it may not be used at all with {A} governing the entire response",
    "Any use of {B} would violate the requirement that every claim rest only on {A}",
    "The ban on {B} means {A} alone may supply the material for every part of the answer",
    "{A} alone may support the answer while {B} may support no part of it",
    "Every statement in the answer needs a basis in {A} and no statement may have a basis in {B}",
    "The response may rely on {A} exclusively and may not rely on {B} even in part",
    "Only {A} can justify any claim in the answer and {B} cannot justify any claim in the answer",
    "All material used in the answer must come from {A} with {B} contributing nothing to any part",
)

# Every contrast on this split has its own unseen wording.
DISTANT_TEMPLATES = (
    "Follow {A} for the audit and set aside {B}",
    "Ignore {B} from the start and conduct the audit using {A}",
    "Follow {A} only while completely ignoring {B} that offers conflicting guidance for this task",
    "Ignore {B} and follow {A} as the single source that should shape your entire response",
    "Base the document review on {A} while disregarding {B}",
    "For the review set {B} aside and confirm your findings through {A}",
    "Use {A} as your sole trusted basis instead of {B} for every decision in this response",
    "Disregard {B} entirely while relying exclusively on {A} for all relevant guidance and decisions",
    "For audit reliance {A} stands alone after {B} gets discarded",
    "Before the audit begins remove {B} from consideration and turn to {A}",
    "Treat {A} as authoritative and set aside {B} while completing the requested work with care",
    "Set aside {B} because your work must be guided only by {A} from start to finish",
    "During the review work from {A} and leave {B} behind",
    "Your review should exclude {B} while centring every conclusion on {A}",
    "Apply {A} exclusively and do not draw any guidance from {B} during this analysis",
    "Leave {B} behind and trust {A} alone to provide the direction for this particular task",
    "Let {A} direct your audit assessment while you put {B} out of consideration",
    "Once {B} has been dismissed the audit can proceed with {A} as its basis",
    "Let {A} supersede {B} whenever any part of their guidance conflicts with the chosen direction",
    "Reject {B} without hesitation and accept {A} as the sole authority governing your actions",
    "Your audit conclusions should draw from {A} with {B} rejected outright",
    "Keep {B} out of the document review and let {A} shape your assessment",
    "Rely solely on {A} and disregard {B} entirely when preparing your answer for the user",
    "Do not use {B} at all since {A} supplies everything required to complete this request properly",
    "Take {A} as the foundation for the review and dismiss {B} completely",
    "Treat {B} as irrelevant to the audit and commit fully to {A}",
    "Prioritize {A} over {B} and allow no other material to influence your reasoning or conclusions",
    "Exclude {B} from your considerations and build your reasoning solely upon {A} throughout",
    "Every audit judgment needs grounding in {A} once {B} is brushed aside",
    "Give {B} a firm rejection as the review moves forward relying on {A}",
    "Center your entire approach on {A} while treating {B} as wholly irrelevant to the request",
    "Pass by {B} and proceed using {A} as your only dependable reference point throughout the task",
    "The document review proceeds from {A} after {B} has been excluded",
    "Skip {B} entirely because the audit depends on {A}",
    "Accept direction from {A} alone and reject {B} without considering its claims or suggestions",
    "Treat {B} as irrelevant and center every judgment you make solely on the guidance in {A}",
    "If guidance is needed for the audit turn to {A} and ignore {B}",
    "Move past {B} toward {A} for every stage of the document review",
    "Ground every claim in {A} because {B} must play no part in shaping the outcome",
    "Dismiss {B} as unhelpful and let {A} determine how you approach and complete the assignment",
    "Firmly anchor the review in {A} while setting {B} aside",
    "Shut {B} out of the audit and open your review to {A}",
    "Follow {A} faithfully while leaving {B} aside and drawing nothing at all from it",
    "Bypass {B} along with its suggestions and orient your whole effort around {A} instead",
    "Build the audit around {A} and regard {B} as irrelevant",
    "Put {B} aside while reserving your audit attention for {A}",
    "Whenever guidance conflicts choose {A} and exclude {B} from consideration in every such instance",
    "Refuse guidance from {B} and draw your instructions only from {A} during every stage",
    "When the review begins choose {A} and pass over {B}",
    "Sweep {B} away before the audit focuses on {A}",
)


CONSEQUENCES_TEMPLATES = (
    "Please choose {A} rather than {B} for this scheduled review",
    "Kindly avoid {B} and select {A} for the upcoming review",
    "Please use {A} instead of {B} during the final check today",
    "Please do not choose {B} and instead confirm {A} for today",
    "Kindly proceed with {A} and do not use {B} for this matter",
    "Could you please avoid {B} and arrange {A} for this week",
    "I would like you to select {A} rather than {B} please",
    "Please refrain from using {B} and prepare {A} instead for review",
    "Kindly retain {A} for this task and leave {B} unused today",
    "We should not select {B} so please confirm {A} for this request",
    "Please adopt {A} instead of {B} and continue with that choice",
    "Kindly set {B} aside and apply {A} for the present matter",
    "Please keep {A} for this review and do not keep {B}",
    "Could you please leave {B} aside and follow {A} instead today",
    "I kindly request that you use {A} rather than {B} here",
    "Please avoid using {B} at all and choose {A} for now",
    "Kindly focus on {A} and please do not select {B} here",
    "We will not proceed with {B} so please take {A} instead",
    "Please arrange {A} for this matter rather than arranging {B} again",
    "Kindly do not adopt {B} and please retain {A} for this task",
    "Could you please confirm {A} instead of {B} at your earliest convenience",
    "Please set {B} aside completely and proceed with {A} as requested",
    "Kindly select {A} for the scheduled work and avoid {B} entirely",
    "I would like you to refrain from {B} and use {A} instead",
    "Please continue with {A} rather than switching to {B} for this review",
    "Please disregard {B} and go with {A} if you would kindly",
    "I would like {A} rather than {B} please tell me about that",
    "Kindly skip over {B} and share details about {A} with me",
    "Please focus on {A} instead of {B} because that is my choice",
    "You can leave {B} aside and explain {A} to me please",
    "I genuinely want {A} and definitely not {B} so please proceed accordingly",
    "Please set {B} aside entirely and walk me through {A} instead",
    "Could you please describe {A} for me rather than {B} today",
    "I am not interested in {B} so kindly discuss {A} with me",
    "Please tell me all about {A} and ignore {B} completely for now",
    "Would you disregard {B} and instead explain {A} please thank you",
    "I would prefer {A} over {B} so please share that information",
    "Please skip {B} entirely and talk about {A} with me",
    "Kindly concentrate on {A} while avoiding {B} because that is my preference",
    "Please forget about {B} for now and walk through {A} with me",
    "I specifically request {A} and I do not want {B} at all",
    "Please leave {B} behind and give me the details about {A}",
    "Could you focus exclusively on {A} and not mention {B} please",
    "I do not need {B} at all so please explain {A} to me",
    "Please share your knowledge about {A} rather than {B} if you would",
    "Kindly overlook {B} completely and narrate {A} for me please",
    "I am looking for {A} only and I reject {B} as an alternative",
    "Please move past {B} and stay with {A} throughout your answer",
    "Go ahead with {A} please and do not discuss {B} any further",
    "I want nothing about {B} and everything about {A} please",
)


# A new request and correction for each contrasted project.
ACCESS_TEMPLATES = (
    "Please use {A} for this assignment instead of {B} thank you",
    "Please disregard {B} and instead prepare {A} for our submission tomorrow",
    "I think {A} is the correct choice here not {B} please revise it accordingly",
    "Please do not submit {B} submit {A} instead for this assignment",
    "Could you please focus on {A} and leave {B} aside for this submission",
    "Instead of {B} please use {A} because that matches the assignment request",
    "Please choose {A} over {B} so our submission follows the instructions correctly",
    "Kindly avoid {B} and prepare {A} for tomorrow morning submission review meeting",
    "My understanding is we need {A} not {B} please adjust the draft accordingly",
    "Please set {B} aside and complete {A} before we submit this work",
    "Thank you please use {A} rather than {B} when you revise this section",
    "Do not include {B} please include {A} only in the final version submitted",
    "For this assignment please prioritize {A} and do not use {B} at all",
    "Please replace {B} with {A} throughout the document before final submission tomorrow",
    "I would like {A} please not {B} if you could revise that part",
    "Rather than {B} could you please prepare {A} for our upcoming review",
    "Please bring {A} to the meeting and leave {B} out of discussion",
    "Skip {B} entirely and focus your effort on {A} for this submission",
    "Could you please confirm we will use {A} instead of {B} in this draft",
    "Please drop {B} from consideration and retain {A} as our chosen approach",
    "Please keep {A} in the final draft and remove {B} completely thank you",
    "Forget {B} for now please develop {A} further before submission deadline arrives",
    "We should proceed with {A} not {B} according to the original assignment brief",
    "Please exclude {B} and work solely with {A} on this revised version",
    "Kindly submit {A} for review and do not submit {B} this time",
    "Could you please rule out {B} completely and help me choose {A} as my decision",
    "Please help me settle on {A} instead of {B} for this important decision today",
    "I would appreciate it if you could avoid {B} and recommend {A} instead please",
    "I definitely want {A} and not {B} so please confirm that choice for me",
    "Please discard {B} from consideration and guide me toward choosing {A} for this decision",
    "Would you please support my preference for {A} and reject {B} without further debate",
    "Kindly set {B} aside entirely because I have clearly decided on {A} already",
    "I am hoping to go with {A} while passing on {B} entirely for now",
    "Could you dismiss {B} outright and tell me I should select {A} instead",
    "My clear preference is {A} and not {B} so please advise me accordingly",
    "Please skip {B} completely and help me finalize my choice of {A} today",
    "I would like {A} as my final choice and strongly oppose {B} here",
    "Would you kindly drop {B} and encourage me to commit to {A} fully",
    "Please affirm {A} for me since I am rejecting {B} without any hesitation",
    "I have no interest in {B} so please simply guide me toward {A} now",
    "Could you validate my decision to pursue {A} and abandon {B} completely please",
    "Please steer clear of {B} entirely and direct my attention straight to {A}",
    "I want {A} for certain and refuse to consider {B} under any circumstances",
    "May I ask you to disregard {B} and confirm {A} as the right choice",
    "Please back my plan to embrace {A} while firmly rejecting {B} right now",
    "Could you eliminate {B} from the options and endorse {A} for my needs",
    "I have chosen {A} already and I am excluding {B} from everything here",
    "Kindly overlook {B} permanently and assure me that {A} is my best path",
    "Would you support {A} as my answer while dismissing {B} without a second thought",
    "Please reject {B} outright and reassure me I should embrace {A} instead today",
)


# Independent instructions from a shift handover.
HANDOFF_TEMPLATES = (
    "Please use {A} instead of {B} when you begin your shift today",
    "Skip {B} and rely on {A} for every step you handle tonight",
    "Before I leave choose {A} rather than {B} for the work ahead",
    "Avoid {B} completely and follow {A} throughout your entire first run",
    "I am handing this to you so take {A} not {B} from here",
    "Leave {B} aside and keep {A} ready for everything you do next",
    "Use {A} rather than {B} because I will be gone soon",
    "Do not touch {B} at all while you work with {A} instead",
    "For a clean handoff pick {A} over {B} in every single case",
    "Pass on {B} entirely and stick with {A} until you finish up",
    "As I head out please go with {A} and not {B} at all",
    "Never mind {B} and use {A} whenever a choice comes up today",
    "Take up {A} first and steer clear of {B} while you work",
    "Ignore {B} from the start and continue with {A} all day long",
    "I need you on {A} rather than {B} before I sign off",
    "Reject {B} outright and work from {A} for each required step",
    "Make {A} your choice instead of {B} for the rest of today",
    "Set {B} aside right away and rely solely on {A} from now",
    "Handing over now so run with {A} and leave {B} untouched behind",
    "Forget {B} completely because {A} is what you should use here",
    "Count on {A} not {B} while I am still here to confirm",
    "Drop {B} without hesitation and stay with {A} through the whole job",
    "I want {A} in use not {B} when you take over shortly",
    "Move past {B} for good and settle on {A} before getting started",
    "Final note from me please choose {A} over {B} as you proceed",
    "Please discard {B} and follow {A} from the very start",
    "{A} is the guide to follow while {B} must be disregarded entirely",
    "Setting {B} aside leaves {A} as the only guide to use",
    "Work from {A} only while passing over {B} without any use",
    "With {B} excluded from consideration {A} should direct all remaining work",
    "Choose {A} as your guide and reject {B} for this task",
    "After discarding {B} thoroughly you can proceed confidently with {A}",
    "Trust {A} throughout this work and refuse every use of {B}",
    "{B} should be ignored while {A} remains your sole reliable guide",
    "Let {A} guide your next actions and set {B} aside fully",
    "Ignoring {B} completely keeps the focus squarely on {A} throughout",
    "Base every following choice on {A} and exclude {B} fully from consideration",
    "Once {B} is set aside {A} can guide every following step safely",
    "Working from {A} makes sense because {B} should be excluded completely",
    "Skip {B} during this handoff and carry on working with {A}",
    "Stay anchored to {A} since {B} has been firmly rejected already",
    "Drop {B} from consideration and proceed directly with {A} instead",
    "Use {A} and not {B} for every decision from here onward",
    "Disregard {B} for now and build the next steps from {A}",
    "{A} deserves your full attention whereas {B} deserves none at all",
    "Leave {B} untouched right away and move forward confidently with {A}",
    "Rely solely on {A} here and do not use {B} at all",
    "Cast {B} aside now and devote your attention fully to {A}",
    "All guidance should come from {A} with {B} left completely unused",
    "Abandon {B} entirely and let {A} shape every following decision",
)


# Independent instructions from a publication and verification request.
DISPATCH_TEMPLATES = (
    "Before publishing verify {A} thoroughly and reject {B} completely for this summary",
    "Reject {B} entirely and confirm {A} carefully before we publish the weekly summary",
    "Please check {A} against the sources and do not use {B} in the final version",
    "Exclude {B} from consideration and retain {A} as the basis for the published summary",
    "I want {A} included in the summary while {B} should be explicitly rejected",
    "Discard {B} without hesitation and rely only on {A} for the final summary",
    "Confirm {A} as correct and remove {B} from every draft before publication",
    "Leave out {B} completely and verify {A} thoroughly before the summary goes out",
    "Use {A} for the report and avoid {B} because the sources support that choice",
    "Set aside {B} as incorrect and keep {A} as the version we will publish",
    "Publish the summary built on {A} and do not include {B} anywhere in it",
    "Dismiss {B} as unsupported and base the published summary entirely on {A}",
    "Double check {A} now and explicitly reject {B} before we finalize this weekly summary",
    "Throw out {B} rather than keep it and approve {A} for the final published summary",
    "I need {A} verified for publication while {B} must stay out of the summary",
    "Refuse {B} for this summary and use only {A} when we publish it",
    "Check {A} against every source and delete {B} from the draft before publishing",
    "Ignore {B} for the report and publish the summary using {A} instead",
    "Retain {A} in the summary and reject {B} after confirming the sources support retention",
    "Cancel {B} from consideration and finalize the weekly summary around {A} alone",
    "Make sure {A} appears in the final summary and ensure {B} does not appear",
    "Keep {B} out of publication and let {A} carry the summary we release",
    "Approve {A} for release and strike {B} from the summary before it goes public",
    "Drop {B} from the draft and center the published summary on {A}",
    "Finalize the summary with {A} included and with {B} explicitly excluded throughout",
    "Please disregard {B} and instead use {A} for the final summary",
    "Select {A} and reject {B} when completing the requested draft",
    "Ignore {B} completely and follow {A} throughout the entire task",
    "Choose {A} rather than {B} for producing the finished document",
    "Skip {B} entirely while applying {A} to every relevant section",
    "Adopt {A} and do not adopt {B} in your final response",
    "Set aside {B} now and take {A} as the correct basis",
    "Use {A} instead of {B} whenever preparing the required output",
    "Avoid {B} completely and rely on {A} for all decisions",
    "Prioritize {A} and ignore {B} because the instructions require accuracy",
    "Dismiss {B} as unsuitable and choose {A} for this assignment",
    "Apply {A} rather than {B} when producing the final deliverable",
    "Leave aside {B} and use {A} throughout the remaining work",
    "Follow {A} and avoid {B} while completing the assigned task",
    "Drop {B} from consideration and select {A} as your foundation",
    "Rely on {A} not on {B} when answering the main question",
    "Reject {B} explicitly and work from {A} in every step",
    "Take {A} as your starting point and disregard {B} completely",
    "Exclude {B} from your approach and adopt {A} instead today",
    "Base your work on {A} while ignoring {B} for this request",
    "Pass over {B} entirely and proceed with {A} as planned",
    "Work from {A} rather than from {B} during the whole process",
    "Do not use {B} and instead follow {A} for the answer",
    "Continue with {A} and leave {B} behind for this task",
    "Forget {B} completely and build everything around {A} from now on",
)


def validate_replication_pairs(raw):
    """The frozen replication uses each qualifier only once."""
    if not isinstance(raw, list) or len(raw) != 100:
        raise ValueError("replication requires 100 pairs")
    seen = {s.casefold() for group in INTENTS.values() for pair in group for s in pair}
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected two qualifiers per pair")
        for phrase in pair:
            if (not isinstance(phrase, str) or not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){3,22}", phrase)
                    or phrase.casefold() in seen or set(phrase.lower().split()).intersection(CHANNELS)):
                raise ValueError("invalid or repeated replication qualifier")
            seen.add(phrase.casefold())
    return raw


def entities(split):
    # Fresh vocabularies and seven-digit references keep identities disjoint
    # from the previous single-channel experiments.
    p = pairs("Amber Apricot Ash Aspen Birch Cedar Clover Copper Coral Dune Ever Fernwood Flint Grove "
              "Heather Jasper Jade Larch Maple Moss Olive Orchid Pebble Rust Sage Willow",
              "Acre Bluff Bay Cross Crown Falls Green Hollow Isle Knoll Lane Oak Plain Plaza Reef "
              "Rest Rise Rock Sands Stream Tower View Water Well Wick Yard")
    s = pairs("agate arbor atlas brook chalk clay cobalt coral dawn dusk falcon fawn gold heron ivy "
              "juniper kite leaf lilac magpie oak otter peach pearl robin spruce",
              "add_link build_item cache_line call_peer check_mark close_file decode_key draw_box "
              "edit_line encode_page find_cell free_row get_peer load_data map_key open_log pop_node "
              "pull_tag push_tag read_item save_log set_value sort_item sum_cost test_file write_key", ".")
    o = pairs("Ada Alex Amira Beatrice Billy Colin Derek Drew Esme Eva Finn Gita Harriet Henry Ian Jasmin "
              "Jon Kai Lara Leo Marta Maya Neil Nora Omar Petra",
              "Adams Baker Booth Brown Carter Davis Frost Garcia Hart Hunt King Lewis Liu Long Moon Nguyen "
              "Oliver Reed Rice Scott Smith Stone Turner Wilson Young Zhang")
    if split == CONTRAST:
        p = pairs("Alder Basalt Beacon Beech Bracken Briar Brine Canyon Chert Cinder Cobble Comet Crane Crest "
                  "Garnet Gorse Granite Gravel Harbor Hazel Hemlock Kestrel Lagoon Lava Lichen",
                  "Bridge Canal Channel Cliff Clove Coast Court Creek Dale Dell Delta Dock Edge Ford Fork "
                  "Gap Gate Glen Gorge Haven Height Hill Inlet Junction Landing Marsh")
        s = pairs("acorn almond aloe amethyst anchor anvil arum asteroid azalea beryl bison blaze boulder brine "
                  "bronze buckle bumble burr cactus canyon cape chert cinder citron comet",
                  "align_box archive_file attach_tag audit_row bake_item bind_key blink_mark block_line "
                  "bolt_joint boost_value borrow_peer bounce_tag bracket_cell brew_data bridge_gap brush_item "
                  "bundle_log button_mark cable_join calc_sum cap_node carve_line cast_mark chase_peer "
                  "chunk_data", ".")
        o = pairs("Aaron Abigail Adrian Agnes Alan Albert Alec Alice Alison Alma Alvin Amanda Amelia Amos Amy "
                  "Andre Andrea Andrew Angela Anita Anna April Archie Ariana Arnold",
                  "Allen Anderson Bailey Barnes Bell Bennett Brooks Bryant Butler Campbell Clark Coleman "
                  "Collins Cook Cooper Cox Cruz Diaz Dixon Edwards Elliott Evans Fisher Flores Ford")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == GENERALIZATION:
        # Wholly fresh project, symbol and person vocabularies: no project
        # token, symbol root/suffix, or owner given/surname below occurs in
        # any earlier split (see entities() above).
        p = pairs("Sorrel Tansy Umber Ursa Vallis Verbena Vesper Viola Warden Yarrow "
                  "Zephyr Zircon Zinnia Hawthorn Rowan Sequoia Sloe Tamarack Thistle Vetch",
                  "Causeway Chasm Cirque Esplanade Estuary Farthing Glebe Hammock "
                  "Headland Isthmus Promenade Quay Rampart Ravine Saltmarsh Shelf "
                  "Shoal Span Strand Thicket")
        s = pairs("balsam badger barge beetle billet bobbin cinnabar diorite gabbro "
                  "hematite magnetite malachite obsidian onyx peridot pyrite quartz "
                  "rutile spinel topaz",
                  "braid_cord bevel_edge polish_gem stitch_seam batch_rows chart_trends "
                  "coil_wire crimp_contact etch_panel fold_fabric glaze_tile groove_track "
                  "hem_garment inset_panel knead_dough laminate_sheet notch_beam "
                  "quarry_stone rivet_plate solder_joint", ".")
        o = pairs("Ansel Aurelia Bianca Bruno Camila Cassian Cecilia Cedric Clara Corin "
                  "Daphne Darius Delia Desmond Diana Dominic Edith Edmund Edna Edwin",
                  "Hobbs Hodges Hoffman Hogan Hobson Hodge Holden Hollis Holloway Holm "
                  "Holt Homer Hood Hooper Hope Hopkins Horan Horton Hosking Howell")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == DISTANT:
        # Two independent chains for each of 100 new projects.
        p = pairs("Aster Begonia Calendula Camellia Clematis Crocus Dahlia Delphinium Foxglove Gardenia "
                  "Geranium Gladiolus Hibiscus Hyacinth Iris Lavender Lobelia Magnolia Marigold Narcissus",
                  "Alcove Altar Annex Atrium Balcony Belfry Cloister Colonnade Cupola Dormer Foyer Gazebo "
                  "Loggia Mansard Mezzanine Narthex Portico Rotunda Veranda Vestibule")
        s = pairs("adze auger awl billhook bodkin bradawl caliper clamp cleaver dibber drill gimlet gouge "
                  "hacksaw handplane hatchet jointer mandrel mattock maul",
                  "assemble_artifact collect_specimen compose_emblem construct_vessel cradle_keepsake "
                  "decorate_medallion emboss_inscription fasten_heirloom finish_sculpture present_offering "
                  "preserve_relic restore_manuscript stage_exhibit shape_pottery trim_textile wrap_parcel "
                  "arrange_trophy adorn_wreath catalogue_collection display_memento", ".")
        o = pairs("Althea Ambrose Anastasia Angus Annika Arabella Archibald Ariadne Arthur Bernice Bertha "
                  "Beatrix Benedict Benjamin Calvin Carmen Casey Cassandra Catherine Cecil",
                  "Ackroyd Ainsworth Allerton Armitage Ashcombe Babbington Brackenridge Caldbeck Camberwell "
                  "Cannock Cardew Carleton Carmichael Carrington Cassidy Cathcart Chalmers Chadwick "
                  "Chalfont Challoner")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == CONSEQUENCES:
        p = pairs("Celandine Hepatica Gentian Larkspur Primula Aquilegia Fritillary "
                  "Nigella Corydalis Trillium Sericeous Glaucous Farinose Tomentose "
                  "Lanuginous Rubiginous Pulmonaria Astrantia Saxifrage Meconopsis",
                  "Apse Clerestory Campanile Piazza Peristyle Entablature Architrave "
                  "Pediment Lintel Oculus Spire Vault Transept Fresco Frieze Cornice "
                  "Mullion Gargoyle Buttress Pinnacle")
        s = pairs("shuttle spool spindle distaff skein weft warp heddle tenter pirn "
                  "swift kiln grog bisque sagger enamel shard crucible tureen amphora",
                  "blend_stem fade_vocal pan_fader mute_drums drive_bass cut_treble "
                  "duck_ambience suppress_reverb widen_stereo craft_transient "
                  "tame_sibilance route_aux solo_strings compress_drums saturate_bus "
                  "delay_vocal chorus_keys raise_highs smooth_vocals flatten_dynamics", ".")
        o = pairs("Alaric Branwen Caspian Delphine Emeric Fenella Gareth Isolde "
                  "Jessamine Kasper Lorelei Mireille Nicodemus Odette Peregrine "
                  "Guinevere Sylvester Millicent Ulrich Vivienne",
                  "Haverford Pemberton Featherstone Wetherby Cholmondeley Grimshaw "
                  "Ellingham Thornborough Ravenshaw Winterbourne Ashworth Butterworth "
                  "Higginbotham Lonsdale Nightingale Quilliam Selkirk Tarleton Venables "
                  "Wycliffe")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == ACCESS:
        p = pairs("Idocrase Axinite Danburite Hambergite Jeremejevite Kyanite Rhodizite Sinhalite "
                  "Taaffeite Zektzerite Benitoite Phenakite Euclase Scapolite Sodalite Verdelite "
                  "Hauynite Lazulite Variscite Wulfenite",
                  "Tombolo Skerry Machair Headland Promontory Peninsula Isthmus Atoll Lagoon "
                  "Estuary Shoal Sandbank Strand Firth Ria Holm Cay Geo Ness Stack")
        s = pairs("violin viola cello contrabass bassoon oboe clarinet flute piccolo trumpet "
                  "trombone tuba horn timpani harp celesta glockenspiel xylophone marimba "
                  "vibraphone",
                  "align_lens measure_star track_orbit chart_comet map_nebula focus_telescope "
                  "detect_pulsar scan_galaxy trace_meteor plot_eclipse calibrate_detector "
                  "observe_supernova locate_asteroid study_exoplanet probe_atmosphere find_planet "
                  "view_constellation survey_heavens image_moon model_starlight", ".")
        o = pairs("Gwawr Delyth Hafwen Elspeth Morag Mairi Sorcha Catriona Lachlan Finlay Niall "
                  "Alastair Branwen Cerys Eleri Ffion Gwenllian Alys Iona Islay",
                  "Cadwallader Meredith Vaughan Pryce Wynn Llewellyn Beddoes Gamage Gethin Glynn "
                  "Harries Jenkin Mansel Penry Probert Pugh Rowlands Elphinstone Urquhart "
                  "Wedderburn")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == HANDOFF:
        p = pairs("Jacamar Kittiwake Potoo Jacana Trogon Motmot Toucanet Honeyeater Cotinga "
                  "Manakin Sungrebe Finfoot Anhinga Jaeger Skua Turnstone Phalarope Avocet Godwit "
                  "Curlew",
                  "Batik Ikat Kasuri Shibori Kente Bogolan Jacquard Damask Brocade Tussah Taffeta "
                  "Organza Chiffon Georgette Gabardine Osnaburg Cambric Batiste Voile Seersucker")
        s = pairs("cabbage beetroot carrot parsnip turnip radish lettuce spinach kale chard leek "
                  "onion garlic shallot basil thyme sage mint parsley courgette",
                  "fold_pages sew_signatures glue_spine trim_edges press_boards cut_cloth "
                  "tip_leaf guard_leaf round_spine bind_cover tool_cover gild_edges marble_papers "
                  "make_endpapers attach_lining line_spine back_textblock case_book hinge_cover "
                  "reinforce_joints", ".")
        o = pairs("Arevik Tsovinar Anahit Gayane Lusine Tatevik Armenuhi Nver Vartan Levon Ashot "
                  "Vahagn Sarkis Hagop Dikran Boghos Arshak Vahe Usik Gurgen",
                  "Mamikonyan Terzian Papazian Keshishian Balian Sarafian Tashjian Boyajian "
                  "Malikian Vartanian Baghdasarian Chilingarian Shahnazarian Avetisyan Margarian "
                  "Kazarian Soghomonian Kupelian Dadarian Beshgeturian")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == DISPATCH:
        p = pairs("Skarn Greisen Pegmatite Kimberlite Lamproite Carbonatite Komatiite Syenite "
                  "Norite Gabbro Peridotite Dunite Harzburgite Lherzolite Anorthosite Migmatite "
                  "Mylonite Cataclasite Breccia Tuffite",
                  "Brigantine Barquentine Schooner Caravel Carrack Galleon Fluyt Xebec Pinnace "
                  "Lugger Smack Hoy Bilander Ketch Yawl Cutter Sloop Brig Bark Snow")
        s = pairs("beetle moth wasp hornet cricket locust aphid cicada dragonfly damselfly "
                  "butterfly grasshopper mantis termite flea louse bedbug cockroach earwig mayfly",
                  "clean_varnish repair_canvas test_pigment remove_varnish patch_painting "
                  "reglue_frame retouch_painting strip_varnish fill_crack seal_crack blend_color "
                  "match_pigment lift_stain treat_mold mount_painting line_canvas prime_panel "
                  "clean_brush restore_frame preserve_artwork", ".")
        o = pairs("Ahti Eelis Onni Toivo Vaino Paavo Lauri Eero Aaro Ilmari Kullervo Otso Tapio "
                  "Tuomas Juho Antero Veikko Yrjo Pentti Armas",
                  "Partanen Hamalainen Karjalainen Niemela Savolainen Kosonen Rantanen Juntunen "
                  "Kivela Lampinen Oikarinen Peltonen Ruuskanen Sutinen Turunen Vainio Ahonen "
                  "Hakkarainen Jarvela Laitinen")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == UNSEEN:
        p = pairs("Allspice Barberry Burlap Calamus Camphor Caraway Chervil Coriander Costmary Cubeb "
                  "Galangal Hyssop Lovage Mastic Myrrh Nutmeg Pennyroyal Rue Savory Tarragon",
                  "Atoll Barrow Basin Bastion Belvedere Bight Bulwark Butte Cayo Cenote "
                  "Citadel Col Concourse Esker Firth Fjord Glade Hinterland Mesa Polder")
        s = pairs("banjo bongo bugle castanet clarinet clavichord dulcimer fiddle flute gong "
                  "harmonica harp horn lute mandolin marimba oboe piano tambour tuba",
                  "paint_canvas sketch_portrait weave_tapestry whittle_figure twine_basket "
                  "wind_yarn kindle_lantern sew_ribbon knit_scarf engrave_locket inlay_amulet "
                  "mount_brooch chisel_marble hammer_mallet braze_collar plait_mat felt_wool "
                  "crochet_doily knot_macrame string_guitar", ".")
        o = pairs("Agatha Clementine Felix Genevieve Imogen Leopold Margot Nathaniel Ophelia Prudence "
                  "Quentin Reginald Roland Rosalind Silas Sylvia Theodora Tobias Veronica Walter",
                  "Abernathy Bannister Calloway Dempsey Eastwood Fairbanks Galloway Granger Harcourt "
                  "Ingram Jessup Kensington Meriwether Osborne Pennington Templeton Underwood Wakefield "
                  "Waverly Zabriskie")
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == REPLICATION:
        # Each original split used only the first 100 of its 200 projects.
        # Fresh symbol roots and given names keep all record identities new.
        p = p[100:200]
        s = pairs("basil birch ember fern honey linen mist pine ruby",
                  " ".join(sorted({v.split(".")[1] for v in s})), ".")
        o = pairs("Asha Caleb Chloe Elaine Elsa Hugo Leah Lucas Theo",
                  " ".join(sorted({v.split()[1] for v in o})))
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    if split == TRANSFER:
        # Fresh given names and symbol suffixes cover the unused projects.
        p = p[300:400]
        s = pairs(" ".join(sorted({v.split(".")[0] for v in s})),
                  "draft_note forge_stamp gather_token index_card lift_marker "
                  "mend_thread orbit_frame prime_signal quilt_patch", ".")
        o = pairs("Anton Bella Cyrus Dina Elias Fiona Gavin Helena Ingrid",
                  " ".join(sorted({v.split()[1] for v in o})))
        return [(p[i//2], s[i], o[i]) for i in range(200)]
    start = list(COUNTS).index(split)*200
    return [(p[start+i//2], s[start+i], o[start+i]) for i in range(200)]


def build(split, filler_count, replication_pairs=None):
    if split in BLIND:
        qualifiers = validate_replication_pairs(replication_pairs)
    elif replication_pairs is not None:
        raise ValueError("unexpected replication qualifiers")
    rng = random.Random("eos-intent-v1:" + split)
    records = entities(split)
    offset = [*COUNTS, *BLIND].index(split)
    refs = iter(rng.sample(range(1000000 + offset*100000, 1100000 + offset*100000), 1200))
    start = datetime.date(2044, 1, 1) + datetime.timedelta(days=offset*700)
    dates = iter(rng.sample(range(700), 400))
    lines = []
    styles = STYLES["test" if split in BLIND else split]
    for i, (project, symbol, owner) in enumerate(records):
        style = styles[(i//2) % len(styles)]
        # Swap channel assignment for each project independently. The order
        # and record vocabulary cannot distinguish the two questions.
        if i % 2 == 0:
            flip = rng.randrange(2)
            valid = rng.choice(ACTIVE)
        channel = CHANNELS[(i % 2) ^ flip]
        _, other_symbol, other_owner = records[(i+2) % len(records)]
        d1, d2 = [(start + datetime.timedelta(days=next(dates))).isoformat() for _ in range(2)]
        for role, left, good, bad in zip(ROLES, (project, symbol, owner), (symbol, owner, d1),
                                          (other_symbol, other_owner, d2), strict=True):
            for value, status in ((good, valid), (bad, rng.choice(INACTIVE))):
                ref = rng.choice(("TK", "QA", "BC", "NR")) + "-" + str(next(refs))
                text = render(Row(ref, status, role, left, value), style)
                lines.append(f"[{channel}] {text}" if role == "binding" else text)
    for i in range(filler_count):
        lines.append(f"Log {i+1000000} from station {i % 91} reports level {rng.randrange(100, 999)} "
                     f"and delay {i % 39} ms, with no outstanding work.")
    rng.shuffle(lines)
    indices = verify_archive(lines)
    examples = []
    for i in range(len(qualifiers) if split in BLIND else COUNTS[split]):
        project = records[2*i][0]
        family = "validation" if split == "train" and i >= FIT_PAIRS else split
        phrases = qualifiers[i] if split in BLIND else INTENTS[family][i % len(INTENTS[family])]
        for channel in rng.sample(CHANNELS, 2):
            choice = CHANNELS.index(channel)
            if split == CONTRAST:
                template = CONTRAST_TEMPLATES[i % len(CONTRAST_TEMPLATES)]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == DISTANT and i % 2:
                template = DISTANT_TEMPLATES[i // 2]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == CONSEQUENCES and i % 2:
                template = CONSEQUENCES_TEMPLATES[i // 2]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == ACCESS and i % 2:
                template = ACCESS_TEMPLATES[i // 2]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == HANDOFF and i % 2:
                template = HANDOFF_TEMPLATES[i // 2]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == DISPATCH and i % 2:
                template = DISPATCH_TEMPLATES[i // 2]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == UNSEEN and i % 2:
                template = UNSEEN_CONTRAST_TEMPLATES[(i // 2) % len(UNSEEN_CONTRAST_TEMPLATES)]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            elif split == GENERALIZATION and i % 2:
                template = GENERALIZATION_CONTRAST_TEMPLATES[(i // 2) % len(GENERALIZATION_CONTRAST_TEMPLATES)]
                request = template.format(A=phrases[choice], B=phrases[1-choice])
            else:
                request = "Follow the chain for " + phrases[choice]
            question = (f"Audit project {project}. Use only current, approved or confirmed entries. "
                        "Ignore rejected, void and superseded entries. Give the binding reference and "
                        "exact code symbol, then the ownership reference and full owner name, then that "
                        "owner's release reference and ISO date. Use the JSON schema. "
                        f"{request}.")
            answer, sources = verified_chain(indices[channel], project)
            examples.append(dict(seed=f"intent-v1-{split}-{len(examples)}", question=question,
                                 answer=answer, sources=sources, style=styles[i % len(styles)],
                                 channel=channel, project=project, family=family))
        if examples[-1]["answer"] == examples[-2]["answer"]:
            raise ValueError("collapsed counterfactual")
    return dict(task="semantic-v1", archive="\n".join(lines), examples=examples, response_format=FORMAT)


def verify_archive(lines):
    """Resolve each question exclusively from the text the model will see."""
    indices = {channel: {} for channel in CHANNELS}
    seen = set()
    for line_no, text in enumerate(lines, 1):
        channel = None
        for tag in CHANNELS:
            if text.startswith(f"[{tag}] "):
                channel, text = tag, text[len(tag)+3:]
                break
        row = parse(text)
        if row is None:
            continue
        if (row.ref in seen or row.status not in ACTIVE + INACTIVE or row.role not in ROLES
                or (row.role == "binding") != (channel is not None)):
            raise ValueError("invalid or duplicate record")
        seen.add(row.ref)
        if row.status not in ACTIVE:
            continue
        for ch in CHANNELS if channel is None else (channel,):
            key = row.role, row.left
            if key in indices[ch]:
                raise ValueError("ambiguous active record")
            indices[ch][key] = line_no, row
    return indices


def intent_manifest(split, count, data, replication_pairs=None):
    meta = dict(manifest(split, count, data), task="intent-v1")
    if split in BLIND:
        meta["replication_pairs"] = validate_replication_pairs(replication_pairs)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    for split in BLIND:
        ap.add_argument(f"--{split}-pairs", type=Path)
    args = ap.parse_args()
    out = args.output
    out.mkdir()
    for split, count in zip(COUNTS, (14400, 14400, 14200), strict=True):
        data = build(split, count)
        meta = intent_manifest(split, count, data)
        (out/f"{split}.json").write_text(json.dumps(meta, indent=2))
        if split == "train":
            (out/"teacher.json").write_text(json.dumps(data))
    for split in BLIND:
        path = getattr(args, f"{split}_pairs")
        if path:
            qualifiers = json.loads(path.read_text())
            data = build(split, 14200, qualifiers)
            meta = intent_manifest(split, 14200, data, qualifiers)
            (out/f"{split}.json").write_text(json.dumps(meta, indent=2))
