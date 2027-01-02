import { describe, it, expect, jest, beforeEach } from '@jest/globals';
import React from 'react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import type { Role } from '../types';

import { EditRoleModal } from './EditRoleModal';

// Capturing mock: the workspace argument is what turns into the
// ``X-MLFLOW-WORKSPACE`` header on the resource-picker list requests.
const mockUseResourceOptionsQuery = jest.fn<(...args: any[]) => any>();
const mockUseWorkspacesEnabled = jest.fn<() => { workspacesEnabled: boolean }>();
const mockAddPermission = jest.fn<(...args: any[]) => Promise<any>>();
const mockUpdatePermission = jest.fn<(...args: any[]) => Promise<any>>();
const mockRemovePermission = jest.fn<(...args: any[]) => Promise<any>>();
let mockRole: Role;

jest.mock('../hooks', () => ({
  useUpdateRole: () => ({ mutateAsync: jest.fn() }),
  useAddPermission: () => ({ mutateAsync: mockAddPermission }),
  useUpdatePermission: () => ({ mutateAsync: mockUpdatePermission }),
  useRemovePermission: () => ({ mutateAsync: mockRemovePermission }),
  useAssignRole: () => ({ mutateAsync: jest.fn() }),
  useUnassignRole: () => ({ mutateAsync: jest.fn() }),
  useRoleDetailQuery: () => ({
    data: { role: mockRole },
    isLoading: false,
  }),
  useRoleUsersQuery: () => ({ data: { assignments: [] }, isLoading: false }),
  useUsersQuery: () => ({ data: { users: [] }, isLoading: false, error: null }),
  useResourceOptionsQuery: (resourceType: string, workspace?: string) =>
    mockUseResourceOptionsQuery(resourceType, workspace),
}));

jest.mock('../../experiment-tracking/hooks/useServerInfo', () => ({
  useWorkspacesEnabled: () => mockUseWorkspacesEnabled(),
}));

beforeEach(() => {
  mockRole = { id: 1, name: 'team-role', description: '', workspace: 'team-a', permissions: [] };
  mockAddPermission.mockReset().mockResolvedValue(undefined);
  mockUpdatePermission.mockReset().mockResolvedValue(undefined);
  mockRemovePermission.mockReset().mockResolvedValue(undefined);
  mockUseResourceOptionsQuery.mockReset();
  mockUseResourceOptionsQuery.mockReturnValue({ options: [], isLoading: false, error: null });
  mockUseWorkspacesEnabled.mockReturnValue({ workspacesEnabled: false });
});

describe('EditRoleModal permission changes', () => {
  beforeEach(() => {
    mockRole.permissions = [{ id: 10, role_id: 1, resource_type: 'run', resource_pattern: '*', permission: 'READ' }];
  });

  const stageReplacement = async (permission = 'EDIT') => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    await user.click(await screen.findByRole('button', { name: 'Remove run all' }));
    await user.click(document.getElementById('admin-role-permission-form-resource-type')!);
    await user.click(await screen.findByRole('option', { name: 'Run' }));
    if (permission !== 'READ') {
      await user.click(document.getElementById('admin-role-permission-form-level')!);
      await user.click(await screen.findByRole('option', { name: permission }));
    }
    await user.click(screen.getByRole('button', { name: 'Add' }));
    return user;
  };

  it('updates an existing grant in place when its permission level is replaced', async () => {
    const onClose = jest.fn();
    renderWithDesignSystem(<EditRoleModal open onClose={onClose} roleId={1} />);
    const user = await stageReplacement();
    await user.click(screen.getByRole('button', { name: 'Review changes' }));
    expect(screen.getByText('run:all → READ → EDIT')).toBeInTheDocument();
    expect(screen.getByText('No new permissions.')).toBeInTheDocument();
    expect(screen.getByText('No permissions to remove.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Apply changes' }));

    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(mockUpdatePermission).toHaveBeenCalledTimes(1);
    expect(mockUpdatePermission).toHaveBeenCalledWith({ role_permission_id: 10, permission: 'EDIT' });
    expect(mockAddPermission).not.toHaveBeenCalled();
    expect(mockRemovePermission).not.toHaveBeenCalled();
  });

  it('keeps the existing grant when its replacement fails', async () => {
    mockUpdatePermission.mockRejectedValue(new Error('Synthetic update failure'));
    const onClose = jest.fn();
    renderWithDesignSystem(<EditRoleModal open onClose={onClose} roleId={1} />);
    const user = await stageReplacement();
    await user.click(screen.getByRole('button', { name: 'Review changes' }));
    await user.click(screen.getByRole('button', { name: 'Apply changes' }));

    expect(await screen.findByText(/Updating run:all → EDIT failed: Synthetic update failure/)).toBeInTheDocument();
    expect(mockUpdatePermission).toHaveBeenCalledTimes(1);
    expect(mockUpdatePermission).toHaveBeenCalledWith({ role_permission_id: 10, permission: 'EDIT' });
    expect(mockAddPermission).not.toHaveBeenCalled();
    expect(mockRemovePermission).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
  });

  it('treats removing and re-adding the same grant as no change', async () => {
    renderWithDesignSystem(<EditRoleModal open onClose={jest.fn()} roleId={1} />);
    await stageReplacement('READ');

    expect(screen.getByRole('button', { name: 'Review changes' })).toBeDisabled();
  });

  it('still adds and removes permissions for different resource keys', async () => {
    const onClose = jest.fn();
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderWithDesignSystem(<EditRoleModal open onClose={onClose} roleId={1} />);
    await user.click(await screen.findByRole('button', { name: 'Remove run all' }));
    // The untouched draft adds experiment:* READ, a different key from run:* READ.
    await user.click(screen.getByRole('button', { name: 'Add' }));
    await user.click(screen.getByRole('button', { name: 'Review changes' }));
    expect(screen.getByText('experiment:all → READ')).toBeInTheDocument();
    expect(screen.getByText('run:all → READ')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Apply changes' }));

    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(mockAddPermission).toHaveBeenCalledTimes(1);
    expect(mockAddPermission).toHaveBeenCalledWith({
      role_id: 1,
      resource_type: 'experiment',
      resource_pattern: '*',
      permission: 'READ',
    });
    expect(mockRemovePermission).toHaveBeenCalledTimes(1);
    expect(mockRemovePermission).toHaveBeenCalledWith(10);
    expect(mockUpdatePermission).not.toHaveBeenCalled();
  });
});

describe('EditRoleModal — workspace targeting on the resource picker', () => {
  it('omits the workspace when workspaces are disabled', async () => {
    // Regression: single-tenant servers reject ANY ``X-MLFLOW-WORKSPACE``
    // header with FEATURE_DISABLED, so the picker query must not receive the
    // role's stored workspace when the workspace feature is off.
    renderWithDesignSystem(<EditRoleModal open onClose={jest.fn()} roleId={1} />);

    expect(await screen.findByText('Add a permission')).toBeInTheDocument();
    expect(mockUseResourceOptionsQuery).toHaveBeenCalledWith('experiment', undefined);
  });

  it("targets the role's workspace when workspaces are enabled", async () => {
    mockUseWorkspacesEnabled.mockReturnValue({ workspacesEnabled: true });
    renderWithDesignSystem(<EditRoleModal open onClose={jest.fn()} roleId={1} />);

    expect(await screen.findByText('Add a permission')).toBeInTheDocument();
    expect(mockUseResourceOptionsQuery).toHaveBeenCalledWith('experiment', 'team-a');
  });
});
