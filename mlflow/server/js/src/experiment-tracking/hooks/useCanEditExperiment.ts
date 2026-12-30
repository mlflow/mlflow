import { NotFoundError } from '@databricks/web-shared/errors';
import { AccountApi } from '../../account/api';
import { useCurrentUserQuery } from '../../account/hooks';
import { useQuery } from '../../common/utils/reactQueryHooks';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { useWorkspacesEnabled } from './useServerInfo';

export const useExperimentPermission = (experimentId: string) => {
  const user = useCurrentUserQuery();
  const username = user.data?.user?.username;
  const isAdmin = Boolean(!user.isError && user.data?.user?.is_admin);
  const workspace = useActiveWorkspace();
  const { workspacesEnabled, loading } = useWorkspacesEnabled();
  const workspaceResolved = (!workspacesEnabled && !loading) || Boolean(workspace);
  const permission = useQuery({
    queryKey: ['experiment-edit-permission', username, workspace, experimentId],
    queryFn: () => AccountApi.getUserPermission(username ?? '', 'experiment', experimentId),
    enabled: Boolean(username && experimentId && workspaceResolved && !isAdmin),
    retry: false,
    refetchOnWindowFocus: false,
  });

  // Missing auth routes return HTML; an auth-enabled missing user returns a JSON 404.
  const authUnavailable =
    user.error instanceof NotFoundError &&
    user.error.response?.headers.get('content-type')?.split(';')[0].trim().toLowerCase() === 'text/html';
  if (!workspaceResolved) {
    return undefined;
  }
  if (authUnavailable || isAdmin) {
    return 'MANAGE';
  }
  return !user.isError && permission.isSuccess ? permission.data.permission : undefined;
};

export const useCanEditExperiment = (experimentId: string): boolean => {
  const permission = useExperimentPermission(experimentId);
  return permission === 'EDIT' || permission === 'MANAGE';
};
