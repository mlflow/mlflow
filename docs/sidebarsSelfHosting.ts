import type { SidebarsConfig } from '@docusaurus/plugin-content-docs';

const sidebarsSelfHosting: SidebarsConfig = {
  selfHostingSidebar: [
    {
      type: 'doc',
      id: 'index',
      label: 'Overview',
      className: 'sidebar-top-level-category',
    },
    {
      type: 'category',
      label: 'Architecture',
      items: [
        {
          type: 'doc',
          id: 'architecture/overview',
          label: 'Overview',
        },
        {
          type: 'doc',
          id: 'architecture/tracking-server',
          label: 'Tracking Server',
        },
        {
          type: 'doc',
          id: 'architecture/backend-store',
          label: 'Backend Store',
        },
        {
          type: 'doc',
          id: 'architecture/trace-store',
          label: 'Trace Storage',
        },
        {
          type: 'doc',
          id: 'architecture/artifact-store',
          label: 'Artifact Store',
        },
      ],
    },
    {
      type: 'doc',
      id: 'plugins/index',
      label: 'MLflow Plugins',
    },
    {
      type: 'category',
      label: 'Workspaces',
      items: [
        {
          type: 'doc',
          id: 'workspaces/index',
          label: 'Overview',
        },
        {
          type: 'doc',
          id: 'workspaces/getting-started',
          label: 'Getting Started',
        },
        {
          type: 'doc',
          id: 'workspaces/configuration',
          label: 'Configuration',
        },
        {
          type: 'doc',
          id: 'workspaces/workspace-providers',
          label: 'Workspace Providers',
        },
        {
          type: 'doc',
          id: 'workspaces/permissions',
          label: 'Permissions',
        },
      ],
    },
    {
      type: 'category',
      label: 'Security',
      items: [
        {
          type: 'doc',
          id: 'security/network',
          label: ' Network Protection',
        },
        {
          type: 'doc',
          id: 'security/basic-http-auth',
          label: 'Username and Password',
        },
        {
          type: 'doc',
          id: 'security/role-based-access-control',
          label: 'Role-Based Access Control',
        },
        {
          type: 'doc',
          id: 'security/sso',
          label: 'SSO (Single Sign-On)',
        },
        {
          type: 'doc',
          id: 'security/custom',
          label: 'Custom Authentication',
        },
        {
          type: 'doc',
          id: 'security/kubernetes',
          label: 'Kubernetes Authentication',
        },
        {
          type: 'doc',
          id: 'security/secure-installs',
          label: 'Secure Installs',
        },
      ],
    },
    {
      type: 'doc',
      id: 'kubernetes-helm',
      label: 'Deploying MLflow on Kubernetes (Helm)',
    },
    {
      type: 'doc',
      id: 'docker-compose',
      label: 'Deploying MLflow with Docker Compose',
    },
    {
      type: 'category',
      label: 'Deploying MLflow to cloud',
      items: [
        {
          type: 'doc',
          id: 'deploy-to-cloud/aws',
          label: 'AWS',
        },
        {
          type: 'doc',
          id: 'deploy-to-cloud/azure',
          label: 'Azure',
        },
        {
          type: 'doc',
          id: 'deploy-to-cloud/gcp',
          label: 'GCP',
        },
      ],
    },
    {
      type: 'doc',
      id: 'webhooks/index',
      label: 'Webhooks',
    },
    {
      type: 'doc',
      id: 'job-containers',
      label: 'Code-based Scorers in Job Containers (Experimental)',
    },
    {
      type: 'doc',
      id: 'migration',
      label: 'Upgrade',
    },
    {
      type: 'doc',
      id: 'migrate-from-file-store',
      label: 'Migrate from File Store',
    },
    {
      type: 'doc',
      id: 'troubleshooting',
      label: 'Troubleshooting & FAQs',
    },
  ],
};

export default sidebarsSelfHosting;
