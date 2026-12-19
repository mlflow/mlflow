import pytest

from mlflow.exceptions import MlflowException
from mlflow.server.auth.entities import Role, RolePermission, UserRoleAssignment
from mlflow.server.auth.permissions import (
    DENY,
    EDIT,
    MANAGE,
    READ,
    RESOURCE_TYPE_EXPERIMENT,
    RESOURCE_TYPE_SCORER,
    RESOURCE_TYPE_SKILL,
    USE,
    VALID_RESOURCE_TYPES,
)

# Every concrete resource type the resolver accepts, excluding the special
# ``"workspace"`` (admin-only grant form) and ``"*"`` (workspace-wide grant
# form). Those two carry their own validation rules and are exercised by
# scope-specific tests rather than the shared parametrised matrix below.
_CONCRETE_RESOURCE_TYPES = sorted(VALID_RESOURCE_TYPES - {"workspace", "*"})
_SKILL_REGISTRY_RESOURCE_TYPES = {RESOURCE_TYPE_SKILL}
_COMMON_CONCRETE_RESOURCE_TYPES = sorted(
    set(_CONCRETE_RESOURCE_TYPES) - _SKILL_REGISTRY_RESOURCE_TYPES
)
_RESOURCE_GRANT_CASES = [
    (resource_type, permission.name, permission)
    for resource_type in _COMMON_CONCRETE_RESOURCE_TYPES
    for permission in (READ, USE, EDIT, MANAGE)
] + [
    (resource_type, permission.name, permission)
    for resource_type in sorted(_SKILL_REGISTRY_RESOURCE_TYPES)
    for permission in (READ, EDIT, MANAGE)
]
from mlflow.server.auth.sqlalchemy_store import NamedRoleGrant, PerUserGrant, SqlAlchemyStore
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.helper_functions import random_str

pytestmark = pytest.mark.notrackingurimock


@pytest.fixture
def store(tmp_sqlite_uri):
    store = SqlAlchemyStore()
    store.init_db(tmp_sqlite_uri)
    return store


@pytest.fixture
def user(store):
    return store.create_user(random_str(), random_str())


@pytest.fixture
def user2(store):
    return store.create_user(random_str(), random_str())


# ---- Role CRUD ----


def test_create_role(store):
    role = store.create_role(name="viewer", workspace="ws1", description="Read-only access")
    assert isinstance(role, Role)
    assert role.name == "viewer"
    assert role.workspace == "ws1"
    assert role.description == "Read-only access"
    assert role.permissions == []


def test_create_role_duplicate(store):
    store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_role(name="viewer", workspace="ws1")
    assert exc.value.message == "Role (name=viewer, workspace=ws1) already exists."


_INVALID_ROLE_FIELDS = [
    ({"name": "a" * 256}, "'Role name' exceeds the maximum length of 255"),
    ({"description": "d" * 1025}, "'Role description' exceeds the maximum length of 1024"),
    ({"name": "role\x00name"}, "'Role name' cannot contain NUL"),
    ({"description": "role\x00name"}, "'Role description' cannot contain NUL"),
]


@pytest.mark.parametrize(("kwargs", "match"), _INVALID_ROLE_FIELDS)
def test_create_role_rejects_values_the_database_would_refuse(store, kwargs, match):
    with pytest.raises(MlflowException, match=match) as exc:
        store.create_role(**{"name": "viewer", "workspace": "ws1", **kwargs})
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    assert store.list_roles(["ws1"]) == []


def test_create_role_accepts_max_length_fields(store):
    role = store.create_role(name="a" * 255, workspace="ws1", description="d" * 1024)
    assert len(role.name) == 255
    assert len(role.description) == 1024


@pytest.mark.parametrize(("kwargs", "match"), _INVALID_ROLE_FIELDS)
def test_update_role_rejects_values_the_database_would_refuse(store, kwargs, match):
    role = store.create_role(name="viewer", workspace="ws1", description="desc")
    with pytest.raises(MlflowException, match=match):
        store.update_role(role.id, **kwargs)
    unchanged = store.get_role(role.id)
    assert unchanged.name == "viewer"
    assert unchanged.description == "desc"


def test_create_role_same_name_different_workspace(store):
    r1 = store.create_role(name="viewer", workspace="ws1")
    r2 = store.create_role(name="viewer", workspace="ws2")
    assert r1.id != r2.id


# Sample names matching the reserved ``__user_`` prefix. Includes both the
# strict synthetic pattern (``__user_<digits>__``) and looser variants
# (admin-author-able lookalikes) so the broader prefix guard is exercised.
_RESERVED_USER_PREFIX_NAMES = [
    "__user_1__",
    "__user_42__",
    "__user_999999__",
    "__user_admin",
    "__user_alice",
    "__user_foo_bar",
    "__user_",
]


@pytest.mark.parametrize("name", _RESERVED_USER_PREFIX_NAMES)
def test_create_role_rejects_reserved_user_prefix(store, name):
    # The ``__user_`` prefix is reserved for synthetic per-user roles created
    # internally by ``grant_user_permission``. Allowing an operator to author
    # a role with that prefix lets them collide with (or shadow) a real
    # user's synthetic role and silently attach grants to that user — a
    # privilege-escalation footgun. The guard covers the whole prefix, not
    # just the strict ``__user_<digits>__`` pattern, so future changes to the
    # synthetic naming scheme can't be hijacked by an existing collision.
    with pytest.raises(MlflowException, match="reserved '__user_' prefix"):
        store.create_role(name=name, workspace="ws1")


@pytest.mark.parametrize("name", _RESERVED_USER_PREFIX_NAMES)
def test_update_role_rejects_reserved_user_prefix(store, name):
    # The same reservation must apply when *renaming* an existing role —
    # otherwise the create-time guard could be bypassed by creating with a
    # normal name and then renaming into the reserved prefix.
    role = store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="reserved '__user_' prefix"):
        store.update_role(role.id, name=name)


def test_get_role(store):
    created = store.create_role(name="editor", workspace="ws1")
    fetched = store.get_role(created.id)
    assert fetched.id == created.id
    assert fetched.name == "editor"
    assert fetched.workspace == "ws1"


def test_get_role_not_found(store):
    with pytest.raises(MlflowException, match="not found"):
        store.get_role(99999)


def test_get_role_by_name(store):
    created = store.create_role(name="editor", workspace="ws1")
    fetched = store.get_role_by_name("ws1", "editor")
    assert fetched.id == created.id


def test_get_role_by_name_not_found(store):
    with pytest.raises(MlflowException, match="not found"):
        store.get_role_by_name("ws1", "nonexistent")


def test_list_roles(store):
    store.create_role(name="viewer", workspace="ws1")
    store.create_role(name="editor", workspace="ws1")
    store.create_role(name="viewer", workspace="ws2")
    store.create_role(name="other", workspace="ws3")

    # Single workspace.
    ws1_roles = store.list_roles(["ws1"])
    assert {r.name for r in ws1_roles} == {"viewer", "editor"}

    # Subset across two workspaces.
    roles = store.list_roles(["ws1", "ws2"])
    assert {(r.workspace, r.name) for r in roles} == {
        ("ws1", "viewer"),
        ("ws1", "editor"),
        ("ws2", "viewer"),
    }

    # Empty iterable is interpreted literally — no roles.
    assert store.list_roles([]) == []

    # ``None`` (default) lists across the whole system — the admin path.
    all_roles = store.list_roles()
    assert {(r.workspace, r.name) for r in all_roles} == {
        ("ws1", "viewer"),
        ("ws1", "editor"),
        ("ws2", "viewer"),
        ("ws3", "other"),
    }


def test_list_users_with_roles_eager_loads_in_one_batch(store, user, user2):
    # Two roles for the first user, one for the second; one extra unassigned
    # role just to confirm we only return roles tied to a user.
    r1 = store.create_role(name="viewer", workspace="ws1")
    r2 = store.create_role(name="editor", workspace="ws2")
    r3 = store.create_role(name="other", workspace="ws3")
    store.create_role(name="unassigned", workspace="ws1")

    store.assign_role_to_user(user.id, r1.id)
    store.assign_role_to_user(user.id, r2.id)
    store.assign_role_to_user(user2.id, r3.id)

    users_with_roles = store.list_users_with_roles()
    by_username = {u.username: roles for u, roles in users_with_roles}

    assert {(r.workspace, r.name) for r in by_username[user.username]} == {
        ("ws1", "viewer"),
        ("ws2", "editor"),
    }
    assert {(r.workspace, r.name) for r in by_username[user2.username]} == {("ws3", "other")}


def test_list_users_with_roles_scoped_to_workspace(store, user, user2):
    admin = store.create_user(random_str(), random_str(), is_admin=True)
    requester = store.create_user(random_str(), random_str())
    outsider = store.create_user(random_str(), random_str())
    store.assign_role_to_user(user.id, store.create_role(name="viewer", workspace="ws1").id)
    store.assign_role_to_user(user2.id, store.create_role(name="editor", workspace="ws1").id)
    store.assign_role_to_user(outsider.id, store.create_role(name="other", workspace="ws2").id)

    scoped = store.list_users_with_roles(workspace="ws1", requester=requester.username)

    assert {u.username for u, _ in scoped} == {
        admin.username,
        requester.username,
        user.username,
        user2.username,
    }
    assert outsider.username in {u.username for u, _ in store.list_users_with_roles()}


def test_list_user_present_workspaces(store, user):
    # No assignments → empty set.
    assert store.list_user_present_workspaces(user.id) == set()

    r1 = store.create_role(name="viewer", workspace="ws1")
    r2 = store.create_role(name="editor", workspace="ws2")
    r3 = store.create_role(name="other", workspace="ws2")

    store.assign_role_to_user(user.id, r1.id)
    store.assign_role_to_user(user.id, r2.id)
    store.assign_role_to_user(user.id, r3.id)

    assert store.list_user_present_workspaces(user.id) == {"ws1", "ws2"}


def test_update_role(store):
    role = store.create_role(name="old-name", workspace="ws1", description="old desc")
    updated = store.update_role(role.id, name="new-name", description="new desc")
    assert updated.name == "new-name"
    assert updated.description == "new desc"


def test_update_role_name_conflict(store):
    store.create_role(name="existing", workspace="ws1")
    role2 = store.create_role(name="other", workspace="ws1")
    with pytest.raises(MlflowException, match="already exists"):
        store.update_role(role2.id, name="existing")


def test_delete_role(store):
    role = store.create_role(name="doomed", workspace="ws1")
    store.delete_role(role.id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_role(role.id)


def test_delete_role_cascades_permissions_and_assignments(store, user):
    role = store.create_role(name="role1", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, role.id)

    store.delete_role(role.id)

    # Role no longer exists
    with pytest.raises(MlflowException, match="not found"):
        store.get_role(role.id)

    # User no longer has the role
    assert store.list_user_roles(user.id) == []


def test_delete_roles_for_workspace(store):
    store.create_role(name="r1", workspace="ws1")
    store.create_role(name="r2", workspace="ws1")
    store.create_role(name="r3", workspace="ws2")

    store.delete_roles_for_workspace("ws1")
    assert store.list_roles(["ws1"]) == []
    assert len(store.list_roles(["ws2"])) == 1


def test_delete_roles_for_workspace_cascades(store, user):
    role = store.create_role(name="r1", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, role.id)

    store.delete_roles_for_workspace("ws1")

    assert store.list_roles(["ws1"]) == []
    assert store.list_user_roles(user.id) == []


# ---- RolePermission CRUD ----


def test_add_role_permission(store):
    role = store.create_role(name="viewer", workspace="ws1")
    rp = store.add_role_permission(role.id, "experiment", "123", "READ")
    assert isinstance(rp, RolePermission)
    assert rp.role_id == role.id
    assert rp.resource_type == "experiment"
    assert rp.resource_pattern == "123"
    assert rp.permission == "READ"


def test_add_role_permission_wildcard(store):
    role = store.create_role(name="viewer", workspace="ws1")
    rp = store.add_role_permission(role.id, "experiment", "*", "READ")
    assert rp.resource_pattern == "*"


def test_add_role_permission_duplicate(store):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "123", "READ")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.add_role_permission(role.id, "experiment", "123", "EDIT")
    assert exc.value.message == (
        f"Role permission (role_id={role.id}, resource_type=experiment, "
        "resource_pattern=123) already exists."
    )


def test_add_role_permission_invalid_permission(store):
    role = store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="Invalid permission"):
        store.add_role_permission(role.id, "experiment", "123", "INVALID")


def test_add_role_permission_invalid_resource_type(store):
    role = store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="Invalid resource type"):
        store.add_role_permission(role.id, "invalid_type", "123", "READ")


@pytest.mark.parametrize(
    ("resource_type", "permission"),
    [
        # The workspace slot names its workspace via the role, never via the pattern.
        ("workspace", "MANAGE"),
        # Sub-resources are wildcard-only grain: a per-id grant could not be enforced in
        # list/search paths, so it must not be writable at all.
        ("run", "EDIT"),
        ("trace", "DENY"),
        ("scorer_version", "EDIT"),
    ],
)
def test_add_role_permission_rejects_a_pattern_the_grain_disallows(
    store, resource_type, permission
):
    role = store.create_role(name=f"grain-role-{resource_type}", workspace="ws1")
    with pytest.raises(MlflowException, match="supports only wildcard"):
        store.add_role_permission(role.id, resource_type, "42", permission)


@pytest.mark.parametrize(
    "grant_method", ["grant_user_permission", "grant_user_resource_permission"]
)
@pytest.mark.parametrize(
    ("resource_type", "permission"),
    [
        ("run", "EDIT"),
        ("trace", "DENY"),
        ("assessment", "DENY"),
        ("logged_model", "EDIT"),
        ("review_queue", "EDIT"),
        ("registered_model_version", "EDIT"),
        ("prompt_version", "DENY"),
        ("scorer_version", "DENY"),
        ("mcp_server_version", "DENY"),
    ],
)
def test_user_grants_reject_a_pattern_the_grain_disallows(
    store, grant_method, resource_type, permission
):
    """Grain must be validated at EVERY write boundary, not only the role API.

    ``matches()`` accepts only ``"*"`` for a wildcard-only type, so a per-id row is stored and then
    silently ignored by the fold. An operator granting or denying one run id would get a success
    response for a grant that does nothing -- and for a DENY that is a false sense of protection.
    """
    store.create_user(f"grain-{grant_method}-{resource_type}", "pw1234567890")
    with pytest.raises(MlflowException, match="supports only wildcard"):
        getattr(store, grant_method)(
            f"grain-{grant_method}-{resource_type}", resource_type, "42", permission
        )


@pytest.mark.parametrize(
    "grant_method", ["grant_user_permission", "grant_user_resource_permission"]
)
def test_user_grants_still_accept_wildcard_and_per_id_where_declared(store, grant_method):
    username = f"grain-ok-{grant_method}"
    store.create_user(username, "pw1234567890")
    # Wildcard on a wildcard-only child.
    getattr(store, grant_method)(username, "run", "*", "EDIT")
    # A per-id grant on a type that declares ID grain is unaffected.
    getattr(store, grant_method)(username, "experiment", "exp-1", "READ")


def test_add_role_permission_accepts_wildcard_for_those_types(store):
    role = store.create_role(name="grain-role-ok", workspace="ws1")
    for resource_type, permission in [
        ("workspace", "MANAGE"),
        ("run", "EDIT"),
        ("scorer_version", "DENY"),
    ]:
        store.add_role_permission(role.id, resource_type, "*", permission)


def test_add_role_permission_nonexistent_role(store):
    with pytest.raises(MlflowException, match="not found"):
        store.add_role_permission(99999, "experiment", "123", "READ")


def test_remove_role_permission(store):
    role = store.create_role(name="viewer", workspace="ws1")
    rp = store.add_role_permission(role.id, "experiment", "123", "READ")
    store.remove_role_permission(rp.id)
    assert store.list_role_permissions(role.id) == []


def test_remove_role_permission_not_found(store):
    with pytest.raises(MlflowException, match="not found"):
        store.remove_role_permission(99999)


def test_list_role_permissions(store):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "1", "READ")
    store.add_role_permission(role.id, "experiment", "2", "EDIT")
    store.add_role_permission(role.id, "registered_model", "*", "READ")

    perms = store.list_role_permissions(role.id)
    assert len(perms) == 3


def test_update_role_permission(store):
    role = store.create_role(name="viewer", workspace="ws1")
    rp = store.add_role_permission(role.id, "experiment", "123", "READ")
    updated = store.update_role_permission(rp.id, "EDIT")
    assert updated.permission == "EDIT"


def test_update_role_permission_not_found(store):
    with pytest.raises(MlflowException, match="not found"):
        store.update_role_permission(99999, "READ")


def test_update_role_permission_invalid_permission(store):
    role = store.create_role(name="viewer", workspace="ws1")
    rp = store.add_role_permission(role.id, "experiment", "123", "READ")
    with pytest.raises(MlflowException, match="Invalid permission"):
        store.update_role_permission(rp.id, "INVALID")


def test_delete_grants_for_experiment(store, user, user2):
    store.grant_user_permission(user.username, RESOURCE_TYPE_EXPERIMENT, "1", MANAGE.name)
    store.grant_user_permission(user2.username, RESOURCE_TYPE_EXPERIMENT, "1", READ.name)
    store.grant_user_permission(user.username, RESOURCE_TYPE_SCORER, "1/my%2Fscorer", MANAGE.name)
    store.grant_user_permission(user.username, RESOURCE_TYPE_EXPERIMENT, "10", MANAGE.name)
    store.grant_user_permission(user.username, RESOURCE_TYPE_SCORER, "10/scorer", MANAGE.name)
    role = store.create_role(random_str(), DEFAULT_WORKSPACE_NAME)
    store.add_role_permission(role.id, RESOURCE_TYPE_EXPERIMENT, "1", READ.name)

    store.delete_grants_for_experiment("1")

    def permission(user_id, resource_type, resource_id):
        return store.get_role_permission_for_resource(
            user_id, resource_type, resource_id, DEFAULT_WORKSPACE_NAME
        )

    assert permission(user.id, RESOURCE_TYPE_EXPERIMENT, "1") is None
    assert permission(user2.id, RESOURCE_TYPE_EXPERIMENT, "1") is None
    assert permission(user.id, RESOURCE_TYPE_SCORER, "1/my%2Fscorer") is None
    assert permission(user.id, RESOURCE_TYPE_EXPERIMENT, "10") == MANAGE
    assert permission(user.id, RESOURCE_TYPE_SCORER, "10/scorer") == MANAGE
    assert [
        (rp.resource_pattern, rp.permission) for rp in store.list_role_permissions(role.id)
    ] == [("1", READ.name)]


# ---- User grant batches ----


def test_grant_user_permissions_commits_batch(store, user):
    store.grant_user_permissions(
        user.username,
        [
            (RESOURCE_TYPE_SKILL, "demo-skill", MANAGE.name),
            (RESOURCE_TYPE_SKILL, "@acme/other-skill", MANAGE.name),
        ],
    )
    for key in ("demo-skill", "@acme/other-skill"):
        assert (
            store.get_role_permission_for_resource(
                user.id, RESOURCE_TYPE_SKILL, key, DEFAULT_WORKSPACE_NAME
            )
            == MANAGE
        )


def test_grant_user_permissions_rolls_back_entire_batch(store, user):
    store.grant_user_permission(user.username, RESOURCE_TYPE_SKILL, "existing", READ.name)
    with pytest.raises(MlflowException, match="Invalid Skill Registry resource_id"):
        store.grant_user_permissions(
            user.username,
            [
                (RESOURCE_TYPE_SKILL, "new", MANAGE.name),
                (RESOURCE_TYPE_SKILL, "existing", MANAGE.name),
                (RESOURCE_TYPE_SKILL, "@acme/", MANAGE.name),
            ],
        )
    assert (
        store.get_role_permission_for_resource(
            user.id, RESOURCE_TYPE_SKILL, "new", DEFAULT_WORKSPACE_NAME
        )
        is None
    )
    assert (
        store.get_role_permission_for_resource(
            user.id, RESOURCE_TYPE_SKILL, "existing", DEFAULT_WORKSPACE_NAME
        )
        == READ
    )


def test_grant_user_permissions_upserts_existing_grants(store, user):
    store.grant_user_permission(user.username, RESOURCE_TYPE_SKILL, "demo", READ.name)
    store.grant_user_permissions(user.username, [(RESOURCE_TYPE_SKILL, "demo", MANAGE.name)])
    assert (
        store.get_role_permission_for_resource(
            user.id, RESOURCE_TYPE_SKILL, "demo", DEFAULT_WORKSPACE_NAME
        )
        == MANAGE
    )


@pytest.mark.parametrize("resource_pattern", ["acme/name", "@", "@acme/", "@acme/name/extra"])
def test_skill_registry_grant_rejects_invalid_resource_pattern(store, user, resource_pattern):
    with pytest.raises(MlflowException, match="Invalid Skill Registry resource_id"):
        store.grant_user_permission(
            user.username, RESOURCE_TYPE_SKILL, resource_pattern, MANAGE.name
        )


def test_skill_registry_role_permission_rejects_invalid_resource_pattern(store):
    role = store.create_role("skill-admin", DEFAULT_WORKSPACE_NAME)
    with pytest.raises(MlflowException, match="Invalid Skill Registry resource_id"):
        store.add_role_permission(role.id, RESOURCE_TYPE_SKILL, "acme/name", MANAGE.name)


def test_skill_registry_grant_allows_resource_type_wildcard(store, user):
    store.grant_user_permission(user.username, RESOURCE_TYPE_SKILL, "*", MANAGE.name)
    assert (
        store.get_role_permission_for_resource(
            user.id, RESOURCE_TYPE_SKILL, "any-skill", DEFAULT_WORKSPACE_NAME
        )
        == MANAGE
    )


# ---- UserRoleAssignment CRUD ----


def test_assign_role_to_user(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    assignment = store.assign_role_to_user(user.id, role.id)
    assert isinstance(assignment, UserRoleAssignment)
    assert assignment.user_id == user.id
    assert assignment.role_id == role.id


def test_assign_role_nonexistent_user(store):
    role = store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="not found"):
        store.assign_role_to_user(99999, role.id)


def test_assign_role_duplicate(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.assign_role_to_user(user.id, role.id)
    with pytest.raises(MlflowException, match="already exists"):
        store.assign_role_to_user(user.id, role.id)


def test_unassign_role_from_user(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.assign_role_to_user(user.id, role.id)
    store.unassign_role_from_user(user.id, role.id)
    assert store.list_user_roles(user.id) == []


def test_unassign_role_not_found(store, user):
    with pytest.raises(MlflowException, match="not found"):
        store.unassign_role_from_user(user.id, 99999)


# ---- Synthetic per-user roles are not writable through the role API ----


def _synthetic_role(store, user):
    store.grant_user_permission(user.username, "experiment", "1", "READ")
    return store.get_role_by_name(DEFAULT_WORKSPACE_NAME, f"__user_{user.id}__")


def _role_rows(store, role_id):
    return [
        (p.resource_type, p.resource_pattern, p.permission)
        for p in store.list_role_permissions(role_id)
    ]


def test_add_role_permission_rejects_synthetic_role(store, user):
    role = _synthetic_role(store, user)
    with pytest.raises(MlflowException, match="per-user role"):
        store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    with pytest.raises(MlflowException, match="per-user role"):
        store.add_role_permission(role.id, "experiment", "2", "READ")
    assert _role_rows(store, role.id) == [("experiment", "1", "READ")]


def test_add_role_permission_accepts_reserved_prefix_role_outside_synthetic_pattern(store):
    # Names matching only the reserved prefix (not ``__user_<int>__``) are not per-user roles,
    # e.g. rows created before the prefix reservation.
    role = store.create_role(name="viewer", workspace="ws1")
    with store.ManagedSessionMaker(read_only=False) as session:
        store._get_role(session, role.id).name = "__user_alice"
    store.add_role_permission(role.id, "experiment", "1", "READ")
    assert _role_rows(store, role.id) == [("experiment", "1", "READ")]


def test_create_role_rejects_reserved_user_prefix_case_insensitively(store):
    with pytest.raises(MlflowException, match="reserved '__user_' prefix"):
        store.create_role(name="__USER_1__", workspace="ws1")
    role = store.create_role(name="viewer", workspace="ws1")
    with pytest.raises(MlflowException, match="reserved '__user_' prefix"):
        store.update_role(role.id, name="__User_1__")


def test_role_api_rejects_synthetic_role_name_in_other_case(store, user, user2):
    # Case-insensitive collations resolve the per-user lookup for ``__user_<id>__`` to a role
    # stored with different casing, so the guards must treat it as the per-user role too.
    role = store.create_role(name="viewer", workspace=DEFAULT_WORKSPACE_NAME)
    rp = store.add_role_permission(role.id, "experiment", "1", "READ")
    with store.ManagedSessionMaker(read_only=False) as session:
        store._get_role(session, role.id).name = f"__USER_{user.id}__"
    with pytest.raises(MlflowException, match="per-user role"):
        store.add_role_permission(role.id, "experiment", "2", "READ")
    with pytest.raises(MlflowException, match="per-user role"):
        store.update_role_permission(rp.id, "MANAGE")
    with pytest.raises(MlflowException, match="per-user role of another user"):
        store.assign_role_to_user(user2.id, role.id)
    store.assign_role_to_user(user.id, role.id)


def test_update_role_permission_rejects_synthetic_role(store, user):
    role = _synthetic_role(store, user)
    [rp] = store.list_role_permissions(role.id)
    with pytest.raises(MlflowException, match="per-user role"):
        store.update_role_permission(rp.id, "MANAGE")
    assert store.get_role_permission(rp.id).permission == "READ"


def test_update_role_rejects_renaming_synthetic_role(store, user):
    role = _synthetic_role(store, user)
    with pytest.raises(MlflowException, match="per-user role"):
        store.update_role(role.id, name="x")
    assert store.get_role(role.id).name == f"__user_{user.id}__"
    updated = store.update_role(role.id, description="notes")
    assert updated.name == f"__user_{user.id}__"
    assert updated.description == "notes"


def test_assign_role_to_user_rejects_another_users_synthetic_role(store, user, user2):
    role = _synthetic_role(store, user)
    with pytest.raises(MlflowException, match="per-user role of another user"):
        store.assign_role_to_user(user2.id, role.id)
    assert store.list_user_roles(user2.id) == []
    # The owner can still receive direct grants.
    store.grant_user_permission(user.username, "experiment", "2", "EDIT")
    assert _role_rows(store, role.id) == [
        ("experiment", "1", "READ"),
        ("experiment", "2", "EDIT"),
    ]


def test_assign_role_to_user_accepts_own_synthetic_role(store, user):
    role = _synthetic_role(store, user)
    store.unassign_role_from_user(user.id, role.id)
    assignment = store.assign_role_to_user(user.id, role.id)
    assert assignment.role_id == role.id


def test_synthetic_role_rows_stay_removable_through_role_api(store, user):
    role = _synthetic_role(store, user)
    [rp] = store.list_role_permissions(role.id)
    store.remove_role_permission(rp.id)
    store.unassign_role_from_user(user.id, role.id)
    store.delete_role(role.id)
    assert store.list_user_roles(user.id) == []


def test_list_user_roles(store, user):
    r1 = store.create_role(name="viewer", workspace="ws1")
    r2 = store.create_role(name="editor", workspace="ws2")
    store.assign_role_to_user(user.id, r1.id)
    store.assign_role_to_user(user.id, r2.id)

    roles = store.list_user_roles(user.id)
    assert len(roles) == 2
    assert {r.name for r in roles} == {"viewer", "editor"}


def test_list_user_roles_for_workspace(store, user):
    r1 = store.create_role(name="viewer", workspace="ws1")
    r2 = store.create_role(name="editor", workspace="ws1")
    r3 = store.create_role(name="viewer", workspace="ws2")
    store.assign_role_to_user(user.id, r1.id)
    store.assign_role_to_user(user.id, r2.id)
    store.assign_role_to_user(user.id, r3.id)

    ws1_roles = store.list_user_roles_for_workspace(user.id, "ws1")
    assert len(ws1_roles) == 2

    ws2_roles = store.list_user_roles_for_workspace(user.id, "ws2")
    assert len(ws2_roles) == 1


def test_list_role_users(store, user, user2):
    role = store.create_role(name="viewer", workspace="ws1")
    store.assign_role_to_user(user.id, role.id)
    store.assign_role_to_user(user2.id, role.id)

    users = store.list_role_users(role.id)
    assert len(users) == 2
    assert {u.user_id for u in users} == {user.id, user2.id}


# ---- Role-based permission resolution ----


def test_get_role_permission_no_roles(store, user):
    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result is None


def test_get_role_permission_specific_match(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "1", "READ")
    store.assign_role_to_user(user.id, role.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result == READ


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # DENY is priority -1, so a max fold would lift it to the positive grant beside it.
        ([("experiment", "1", "DENY"), ("experiment", "1", "MANAGE")], DENY),
        ([("experiment", "1", "MANAGE"), ("experiment", "1", "DENY")], DENY),
        ([("experiment", "*", "DENY"), ("experiment", "1", "READ")], DENY),
        ([("experiment", "1", "DENY")], DENY),
        # A workspace admin is not restrictable, so that precedes DENY -- matching
        # `resolve_permissions`, which short-circuits to MANAGE before consulting DENY.
        ([("experiment", "1", "DENY"), ("workspace", "*", "MANAGE")], MANAGE),
        # A DENY on a different resource type must not reach this key.
        ([("registered_model", "m1", "DENY"), ("experiment", "1", "READ")], READ),
    ],
)
def test_get_role_permission_deny_is_not_lifted_by_a_positive_grant(store, user, rows, expected):
    for index, (resource_type, pattern, permission) in enumerate(rows):
        role = store.create_role(name=f"role-{index}", workspace="ws1")
        store.add_role_permission(role.id, resource_type, pattern, permission)
        store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == expected


@pytest.mark.parametrize("spelling", ["01", " 1", "+1"])
def test_get_role_permission_matches_every_spelling_of_an_experiment_id(store, user, spelling):
    role = store.create_role(name="denied", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "1", "DENY")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", spelling, "ws1") == DENY


def test_add_role_permission_stores_the_canonical_experiment_id(store):
    role = store.create_role(name="canonical", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "01", "READ")
    store.add_role_permission(role.id, "scorer", "+1/my%2Fscorer", "DENY")

    patterns = {(p.resource_type, p.resource_pattern) for p in store.list_role_permissions(role.id)}
    assert patterns == {("experiment", "1"), ("scorer", "1/my%2Fscorer")}


def test_user_grants_on_an_experiment_id_spelling_are_revoked_by_another(store, user):
    store.grant_user_resource_permission(user.username, "experiment", "01", "READ")
    assert store.get_experiment_permission("1", user.username).permission == "READ"

    store.revoke_user_resource_permission(user.username, "experiment", " 1")
    with pytest.raises(MlflowException, match="not found"):
        store.get_experiment_permission("1", user.username)


def test_legacy_experiment_and_scorer_permissions_use_the_canonical_experiment_id(store, user):
    store.create_experiment_permission("01", user.username, "READ")
    assert store.get_experiment_permission("+1", user.username).permission == "READ"
    store.delete_experiment_permission("1", user.username)

    assert SqlAlchemyStore._scorer_pattern("01", "a/b") == "1/a%2Fb"
    store.create_scorer_permission("01", "a/b", user.username, "READ")
    assert store.get_scorer_permission("1", "a/b", user.username).permission == "READ"


def test_get_role_permission_no_match(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "1", "READ")
    store.assign_role_to_user(user.id, role.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "999", "ws1")
    assert result is None


def test_get_role_permission_wildcard_match(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "any-id", "ws1")
    assert result == EDIT


def test_get_role_permission_union_of_multiple_roles(store, user):
    r1 = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(r1.id, "experiment", "1", "READ")
    store.assign_role_to_user(user.id, r1.id)

    r2 = store.create_role(name="editor", workspace="ws1")
    store.add_role_permission(r2.id, "experiment", "1", "EDIT")
    store.assign_role_to_user(user.id, r2.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result == EDIT


def test_get_role_permission_wildcard_and_specific_union(store, user):
    role = store.create_role(name="mixed", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.add_role_permission(role.id, "experiment", "1", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    # Experiment 1 gets EDIT (higher of READ wildcard and EDIT specific)
    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result == EDIT

    # Other experiments get READ from wildcard
    result = store.get_role_permission_for_resource(user.id, "experiment", "999", "ws1")
    assert result == READ


def test_get_role_permission_workspace_admin(store, user):
    role = store.create_role(name="ws-admin", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    # Workspace-wide MANAGE applies to any resource type.
    result = store.get_role_permission_for_resource(user.id, "experiment", "any-id", "ws1")
    assert result == MANAGE

    result = store.get_role_permission_for_resource(user.id, "registered_model", "m1", "ws1")
    assert result == MANAGE


def test_workspace_use_does_not_fold_into_resource_lookups(store, user):
    # USE is the "member" tier: confers create + workspace-tier access only.
    role = store.create_role(name="user", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "USE")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") is None
    assert store.get_role_permission_for_resource(user.id, "registered_model", "m1", "ws1") is None
    assert store.get_role_permission_for_resource(user.id, "gateway_endpoint", "e1", "ws1") is None
    # Workspace-tier query still finds it (used by _user_can_create_in_workspace).
    assert store.get_role_permission_for_resource(user.id, "workspace", "*", "ws1") == USE


def test_workspace_manage_folds_across_resource_types(store, user):
    # MANAGE still folds — workspace admins see and manage every resource.
    role = store.create_role(name="ws-admin", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == MANAGE
    assert (
        store.get_role_permission_for_resource(user.id, "registered_model", "m1", "ws1") == MANAGE
    )
    assert (
        store.get_role_permission_for_resource(user.id, "gateway_endpoint", "e1", "ws1") == MANAGE
    )


def test_workspace_use_plus_specific_grant_returns_specific(store, user):
    # USE doesn't fold; the specific EDIT grant stands alone.
    role = store.create_role(name="mixed", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "USE")
    store.add_role_permission(role.id, "experiment", "42", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == EDIT
    assert store.get_role_permission_for_resource(user.id, "experiment", "99", "ws1") is None


def test_is_workspace_admin(store, user):
    role = store.create_role(name="ws-admin", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    assert store.is_workspace_admin(user.id, "ws1") is True
    assert store.is_workspace_admin(user.id, "ws2") is False


def test_is_workspace_admin_requires_manage(store, user):
    # A non-MANAGE workspace-wide grant does not make the user a WP admin.
    role = store.create_role(name="ws-user", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "USE")
    store.assign_role_to_user(user.id, role.id)

    assert store.is_workspace_admin(user.id, "ws1") is False


def test_list_role_grants_for_user_in_workspace(store, user):
    # Role with specific + wildcard experiment grants + workspace-wide grant.
    role = store.create_role(name="multi", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "42", "EDIT")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.add_role_permission(role.id, "workspace", "*", "USE")
    # Unrelated grant on another resource type.
    store.add_role_permission(role.id, "registered_model", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    grants = store.list_role_grants_for_user_in_workspace(user.id, "ws1", "experiment")
    assert sorted(grants) == sorted([("42", "EDIT"), ("*", "READ")])


@pytest.mark.parametrize("resource_type", sorted(VALID_RESOURCE_TYPES))
@pytest.mark.parametrize("permission", [USE, MANAGE])
def test_list_role_grants_workspace_tier_matches_resource_resolution(
    store, user, resource_type, permission
):
    role = store.create_role(name="workspace-role", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", permission.name)
    store.assign_role_to_user(user.id, role.id)

    expected = (
        [("*", permission.name)] if resource_type == "workspace" or permission == MANAGE else []
    )
    assert store.list_role_grants_for_user_in_workspace(user.id, "ws1", resource_type) == expected
    assert store.get_role_permission_for_resource(user.id, resource_type, "42", "ws1") == (
        permission if expected else None
    )


def test_list_role_grants_for_user_in_workspace_cross_workspace(store, user):
    # Grants in ws2 should not surface when querying ws1.
    role = store.create_role(name="other-ws", workspace="ws2")
    store.add_role_permission(role.id, "experiment", "99", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    assert store.list_role_grants_for_user_in_workspace(user.id, "ws1", "experiment") == []


def test_list_role_grants_for_user_in_workspace_no_roles(store, user):
    assert store.list_role_grants_for_user_in_workspace(user.id, "ws1", "experiment") == []


def test_list_role_grants_for_user_in_workspace_rejects_invalid_resource_type(store, user):
    with pytest.raises(MlflowException, match="Invalid resource type"):
        store.list_role_grants_for_user_in_workspace(user.id, "ws1", "not_a_type")


def test_list_workspace_admin_workspaces(store, user):
    # WP admin in ws1 + ws3, regular member in ws2.
    admin_ws1 = store.create_role(name="wa1", workspace="ws1")
    store.add_role_permission(admin_ws1.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, admin_ws1.id)
    admin_ws3 = store.create_role(name="wa3", workspace="ws3")
    store.add_role_permission(admin_ws3.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, admin_ws3.id)
    member_ws2 = store.create_role(name="mem", workspace="ws2")
    store.add_role_permission(member_ws2.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, member_ws2.id)

    assert store.list_workspace_admin_workspaces(user.id) == {"ws1", "ws3"}


def test_list_workspace_admin_workspaces_ignores_non_manage(store, user):
    # A workspace-wide grant with a non-MANAGE permission should not count.
    role = store.create_role(name="user", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "USE")
    store.assign_role_to_user(user.id, role.id)

    assert store.list_workspace_admin_workspaces(user.id) == set()


# ---- Resolver coverage: cross-workspace isolation, NO_PERMISSIONS, resource types ----


def test_resolver_cross_workspace_isolation(store, user):
    """A role scoped to ws1 must not grant anything when resolving in ws2,
    even if the user has the role assigned and the permission pattern matches.
    """
    role = store.create_role(name="editor", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    # ws1: resolver finds the role and returns EDIT.
    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == EDIT
    # ws2: no role tied to ws2 for this user — resolver returns None.
    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws2") is None


def test_resolver_role_assignment_in_other_workspace_doesnt_leak(store, user):
    r_ws1 = store.create_role(name="ws1-editor", workspace="ws1")
    store.add_role_permission(r_ws1.id, "experiment", "*", "EDIT")
    store.assign_role_to_user(user.id, r_ws1.id)

    r_ws2 = store.create_role(name="ws2-reader", workspace="ws2")
    store.add_role_permission(r_ws2.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, r_ws2.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == EDIT
    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws2") == READ
    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws3") is None


def _insert_raw_role_permission(store, role_id, resource_type, resource_pattern, permission):
    """Bypass ``add_role_permission``'s scope-aware validator to seed a row that
    pre-dates the simplified model. ``NO_PERMISSIONS`` rows can no longer be
    created through the public API, but legacy databases may still carry them
    from when the early RBAC API accepted any value — the resolver continues to
    honour them as explicit denies for backwards compatibility.
    """
    from sqlalchemy import text

    with store.ManagedSessionMaker() as session:
        session.execute(
            text(
                "INSERT INTO role_permissions"
                " (role_id, resource_type, resource_pattern, permission)"
                " VALUES (:role_id, :resource_type, :resource_pattern, :permission)"
            ),
            {
                "role_id": role_id,
                "resource_type": resource_type,
                "resource_pattern": resource_pattern,
                "permission": permission,
            },
        )


def test_resolver_returns_no_permissions_when_role_only_has_no_permissions(store, user):
    """Backwards-compat: a pre-existing ``NO_PERMISSIONS`` row from the early RBAC
    API is still honoured by the resolver as an explicit deny — the function
    returns the ``NO_PERMISSIONS`` Permission object rather than ``None``.
    """
    role = store.create_role(name="locked", workspace="ws1")
    _insert_raw_role_permission(store, role.id, "experiment", "*", "NO_PERMISSIONS")
    store.assign_role_to_user(user.id, role.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result is not None
    assert result.name == "NO_PERMISSIONS"


def test_resolver_no_permissions_loses_to_any_positive_grant(store, user):
    """Backwards-compat: when a user has both a legacy ``NO_PERMISSIONS`` row and
    a positive grant (from different roles), the positive grant wins. Mirrors
    the ``max_permission`` policy where explicit grants outrank explicit denies.
    """
    r_deny = store.create_role(name="deny", workspace="ws1")
    _insert_raw_role_permission(store, r_deny.id, "experiment", "*", "NO_PERMISSIONS")
    store.assign_role_to_user(user.id, r_deny.id)

    r_read = store.create_role(name="reader", workspace="ws1")
    store.add_role_permission(r_read.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, r_read.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == READ


def test_resolver_unassigned_role_doesnt_grant(store, user):
    """A role in the workspace with the right permissions doesn't help if the
    user isn't assigned to it.
    """
    role = store.create_role(name="editor", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "EDIT")
    # Intentionally skip assign_role_to_user.

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") is None


def test_resolver_resource_type_filter(store, user):
    """A grant on resource_type=registered_model does not satisfy an
    experiment lookup (and vice versa). Only the ``workspace`` resource type
    promotes across all types.
    """
    role = store.create_role(name="models-only", workspace="ws1")
    store.add_role_permission(role.id, "registered_model", "*", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") is None
    assert store.get_role_permission_for_resource(user.id, "registered_model", "m1", "ws1") == EDIT


# ---- Resolver coverage: permission hierarchy matrix ----


@pytest.mark.parametrize(
    ("resource_type", "granted", "expected"),
    _RESOURCE_GRANT_CASES,
)
def test_resolver_returns_granted_permission_for_each_resource_type(
    store, user, resource_type, granted, expected
):
    """For each (resource_type, granted_permission) pair, resolving the user's
    permission on a specific resource of that type returns exactly the granted
    permission. This ensures the resolver applies uniformly across every
    resource type the system knows about.
    """
    role = store.create_role(name=f"{resource_type}-{granted}", workspace="ws1")
    store.add_role_permission(role.id, resource_type, "*", granted)
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, resource_type, "id", "ws1") == expected


@pytest.mark.parametrize("resource_type", _CONCRETE_RESOURCE_TYPES)
def test_resolver_workspace_grant_promotes_to_every_resource_type(store, user, resource_type):
    """``(workspace, *, MANAGE)`` should grant MANAGE on every known resource
    type in the role's workspace. This is the workspace admin short-circuit —
    if it regresses, workspace admins silently lose authority over specific
    resource types.
    """
    role = store.create_role(name="ws-admin", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, resource_type, "any-id", "ws1") == MANAGE


@pytest.mark.parametrize(
    ("granted", "expected"),
    [
        ("USE", None),
        ("MANAGE", MANAGE),
    ],
)
def test_resolver_workspace_grant_folds_for_manage_only(store, user, granted, expected):
    role = store.create_role(name=f"ws-{granted}", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", granted)
    store.assign_role_to_user(user.id, role.id)

    for resource_type in _CONCRETE_RESOURCE_TYPES:
        assert (
            store.get_role_permission_for_resource(user.id, resource_type, "id", "ws1") == expected
        )


def test_resolver_workspace_grant_scoped_to_role_workspace(store, user):
    """A workspace-wide grant in ws1 has no effect when resolving in ws2 —
    the role's workspace scopes the grant.
    """
    role = store.create_role(name="ws1-admin", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == MANAGE
    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws2") is None


# ---- Resolver coverage: pattern matching completeness ----


def test_resolver_specific_pattern_does_not_apply_to_different_id(store, user):
    role = store.create_role(name="e42-editor", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "42", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == EDIT
    assert store.get_role_permission_for_resource(user.id, "experiment", "99", "ws1") is None


def test_resolver_wildcard_applies_to_any_id(store, user):
    role = store.create_role(name="any-experiment", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, role.id)

    for eid in ["1", "42", "long-uuid-6a4c"]:
        assert store.get_role_permission_for_resource(user.id, "experiment", eid, "ws1") == READ


def test_resolver_specific_outranks_wildcard_when_higher(store, user):
    # Specific grant > wildcard grant → specific wins.
    role = store.create_role(name="mixed", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.add_role_permission(role.id, "experiment", "42", "EDIT")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == EDIT
    assert store.get_role_permission_for_resource(user.id, "experiment", "99", "ws1") == READ


def test_resolver_wildcard_outranks_specific_when_higher(store, user):
    """Wildcard grant > specific grant → wildcard wins (best grant policy,
    not "most specific wins"). This prevents an operator from accidentally
    *downgrading* a user's access by adding a narrower grant with a lower
    permission level.
    """
    role = store.create_role(name="mixed", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "EDIT")
    store.add_role_permission(role.id, "experiment", "42", "READ")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == EDIT
    assert store.get_role_permission_for_resource(user.id, "experiment", "99", "ws1") == EDIT


# ---- Resolver coverage: multi-role union ----


def test_resolver_union_picks_max_across_roles(store, user):
    # Permissions union across all roles assigned to the user — max wins.
    r1 = store.create_role(name="r1", workspace="ws1")
    store.add_role_permission(r1.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, r1.id)

    r2 = store.create_role(name="r2", workspace="ws1")
    store.add_role_permission(r2.id, "experiment", "*", "USE")
    store.assign_role_to_user(user.id, r2.id)

    r3 = store.create_role(name="r3", workspace="ws1")
    store.add_role_permission(r3.id, "experiment", "*", "MANAGE")
    store.assign_role_to_user(user.id, r3.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1") == MANAGE


def test_resolver_union_mixes_workspace_use_and_resource_grants(store, user):
    # USE doesn't fold; specific READ wins.
    r_ws = store.create_role(name="ws-user", workspace="ws1")
    store.add_role_permission(r_ws.id, "workspace", "*", "USE")
    store.assign_role_to_user(user.id, r_ws.id)

    r_specific = store.create_role(name="one-reader", workspace="ws1")
    store.add_role_permission(r_specific.id, "experiment", "42", "READ")
    store.assign_role_to_user(user.id, r_specific.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == READ


def test_resolver_union_mixes_workspace_manage_and_resource_grants(store, user):
    # MANAGE folds and wins against any lesser specific grant.
    r_ws = store.create_role(name="ws-admin", workspace="ws1")
    store.add_role_permission(r_ws.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, r_ws.id)

    r_specific = store.create_role(name="one-reader", workspace="ws1")
    store.add_role_permission(r_specific.id, "experiment", "42", "READ")
    store.assign_role_to_user(user.id, r_specific.id)

    assert store.get_role_permission_for_resource(user.id, "experiment", "42", "ws1") == MANAGE


# ---- Legacy workspace_permissions as workspace admin source ----
#
# Pre-RBAC operators relied on `workspace_permissions` MANAGE to convey workspace-wide
# admin authority. The workspace admin helpers must still recognize that grant,
# otherwise operators mid-migration (or just not yet using roles) silently lose admin
# status behind RBAC-aware validators.


def test_is_workspace_admin_honors_legacy_workspace_permissions(store, user):
    store.set_workspace_permission("ws1", user.username, "MANAGE")

    assert store.is_workspace_admin(user.id, "ws1") is True
    assert store.is_workspace_admin(user.id, "ws2") is False


def test_is_workspace_admin_ignores_non_manage_legacy(store, user):
    store.set_workspace_permission("ws1", user.username, "USE")

    assert store.is_workspace_admin(user.id, "ws1") is False


def test_list_workspace_admin_workspaces_unions_role_and_legacy(store, user):
    # Role admin in ws1, legacy MANAGE in ws2, legacy USE in ws3 (should not count).
    role = store.create_role(name="wa1", workspace="ws1")
    store.add_role_permission(role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, role.id)
    store.set_workspace_permission("ws2", user.username, "MANAGE")
    store.set_workspace_permission("ws3", user.username, "USE")

    assert store.list_workspace_admin_workspaces(user.id) == {"ws1", "ws2"}


def test_is_workspace_admin_of_any_of_users_workspaces_legacy_admin(store, user, user2):
    # Admin authority via legacy, target presence via role.
    store.set_workspace_permission("ws1", user.username, "MANAGE")
    target_role = store.create_role(name="member", workspace="ws1")
    store.add_role_permission(target_role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user2.id, target_role.id)

    assert store.is_workspace_admin_of_any_of_users_workspaces(user.id, user2.id) is True


def test_is_workspace_admin_of_any_of_users_workspaces_legacy_target(store, user, user2):
    # Admin authority via role, target presence via legacy.
    admin_role = store.create_role(name="wa", workspace="ws1")
    store.add_role_permission(admin_role.id, "workspace", "*", "MANAGE")
    store.assign_role_to_user(user.id, admin_role.id)
    store.set_workspace_permission("ws1", user2.username, "USE")

    assert store.is_workspace_admin_of_any_of_users_workspaces(user.id, user2.id) is True


def test_is_workspace_admin_of_any_of_users_workspaces_no_overlap(store, user, user2):
    # Admin in ws1, target present only in ws2 → no intersection.
    store.set_workspace_permission("ws1", user.username, "MANAGE")
    store.set_workspace_permission("ws2", user2.username, "USE")

    assert store.is_workspace_admin_of_any_of_users_workspaces(user.id, user2.id) is False


def test_get_role_permission_does_not_cross_workspace(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, role.id)

    # Should not apply in ws2
    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws2")
    assert result is None


def test_get_role_permission_different_resource_types(store, user):
    role = store.create_role(name="viewer", workspace="ws1")
    store.add_role_permission(role.id, "experiment", "*", "READ")
    store.assign_role_to_user(user.id, role.id)

    # Should not match registered_model
    result = store.get_role_permission_for_resource(user.id, "registered_model", "m1", "ws1")
    assert result is None

    # Should match experiment
    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result == READ


def test_prompt_and_registered_model_grants_do_not_cross_resolve(store, user):
    """A grant on `(registered_model, foo)` must NOT satisfy a request for
    `(prompt, foo)` and vice versa — the resource_type discriminant has to
    isolate the two namespaces post-promotion.
    """
    role = store.create_role(name="grants", workspace="ws1")
    store.add_role_permission(role.id, "registered_model", "foo", "READ")
    store.add_role_permission(role.id, "prompt", "bar", "MANAGE")
    store.assign_role_to_user(user.id, role.id)

    assert store.get_role_permission_for_resource(user.id, "prompt", "foo", "ws1") is None
    assert store.get_role_permission_for_resource(user.id, "registered_model", "bar", "ws1") is None
    assert store.get_role_permission_for_resource(user.id, "registered_model", "foo", "ws1") == READ
    assert store.get_role_permission_for_resource(user.id, "prompt", "bar", "ws1") == MANAGE


@pytest.mark.parametrize(
    ("perms", "expected"),
    [
        ([("experiment", "1", "READ"), ("experiment", "1", "MANAGE")], MANAGE),
        ([("experiment", "1", "USE"), ("experiment", "1", "EDIT")], EDIT),
        ([("experiment", "*", "READ"), ("experiment", "1", "USE")], USE),
    ],
)
def test_get_role_permission_picks_highest(store, user, perms, expected):
    for i, (rtype, pattern, perm) in enumerate(perms):
        role = store.create_role(name=f"role-{i}", workspace="ws1")
        store.add_role_permission(role.id, rtype, pattern, perm)
        store.assign_role_to_user(user.id, role.id)

    result = store.get_role_permission_for_resource(user.id, "experiment", "1", "ws1")
    assert result == expected


def test_list_named_role_grants_for_resource_ignores_wildcard_and_per_user_grants(store, user):
    role = store.create_role(name="readers", workspace=DEFAULT_WORKSPACE_NAME)
    store.add_role_permission(role.id, "registered_model", "*", READ.name)
    store.grant_user_permission(user.username, "registered_model", "renamed", MANAGE.name)
    resource_types = ["registered_model", "prompt"]

    # A model named "*" (created before wildcard names were rejected) can still be renamed.
    assert store.list_named_role_grants_for_resource(resource_types, ["*", "renamed"]) == []

    store.add_role_permission(role.id, "prompt", "renamed", DENY.name)
    assert store.list_named_role_grants_for_resource(resource_types, ["*", "renamed"]) == [
        NamedRoleGrant("readers", "prompt", "renamed", DENY.name)
    ]


def test_list_per_user_grants_for_resource_ignores_named_roles_and_wildcards(store, user, user2):
    role = store.create_role(name="readers", workspace=DEFAULT_WORKSPACE_NAME)
    store.add_role_permission(role.id, "registered_model", "renamed", DENY.name)
    store.grant_user_permission(user.username, "registered_model", "*", READ.name)
    resource_types = ["registered_model", "prompt"]

    assert store.list_per_user_grants_for_resource(resource_types, ["*", "renamed"]) == []

    store.grant_user_permission(user2.username, "prompt", "renamed", MANAGE.name)
    store.grant_user_permission(user.username, "registered_model", "renamed", READ.name)
    assert store.list_per_user_grants_for_resource(resource_types, ["*", "renamed"]) == sorted([
        PerUserGrant(user.username, "registered_model", "renamed", READ.name),
        PerUserGrant(user2.username, "prompt", "renamed", MANAGE.name),
    ])
